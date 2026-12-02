#include "staging/models/flint/cache_adapter.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <utility>
#include <vector>

#include "src/runtime/cache/completion.hpp"
#include "src/runtime/hip/snapshot_copy.hpp"
#include "staging/models/flint/config.hpp"
#include "staging/models/flint/kernels/rocm/executor.hpp"

namespace gufo::models::flint {
namespace {

using cache::Rows;
using cache::TransferResult;

// Every transfer here is synchronous on the executor's default stream, so a
// completion is born settled.
class DoneSignal final : public cache::CompletionSignal {
public:
  explicit DoneSignal(TransferResult r) : result_(r) {}
  [[nodiscard]] bool Ready() const noexcept override { return true; }
  [[nodiscard]] TransferResult Wait() noexcept override { return result_; }

private:
  TransferResult result_;
};

cache::Completion Done(TransferResult r = TransferResult::kSucceeded) {
  return cache::Completion(std::make_unique<DoneSignal>(r));
}

// Check that a set of [first, end) ranges covers a whole component span.
bool Covered(std::vector<std::pair<std::size_t, std::size_t>> ranges,
             std::size_t first, std::size_t end) {
  std::ranges::sort(ranges);
  std::size_t frontier = first;
  for (const auto& [a, b] : ranges) {
    if (a > frontier)
      return false;
    frontier = std::max(frontier, b);
  }
  return frontier >= end;
}

// The cache's host buffer can span adjacent pinned registrations and HIP
// rejects a copy whose host range straddles two; the core snapshot copies
// split there. They queue on the default stream, so always wait (after a
// failed submission as well: callers reuse the buffer once a copy returns).
void Settle(hipError_t submitted, const char* what) {
  if (submitted != hipSuccess)
    (void)hipGetLastError();  // clear so the next launch check is clean
  const hipError_t settled = hipStreamSynchronize(nullptr);
  if (submitted != hipSuccess || settled != hipSuccess)
    throw std::runtime_error(
        std::string("flint state copy: ") + what + ": " +
        hipGetErrorString(submitted != hipSuccess ? submitted : settled));
}

constexpr std::uint32_t kLayoutVersion = 1;
constexpr std::size_t kPrivateHeaderBytes = 16;
constexpr Rows kRowsPerChunk = 256;
constexpr std::uint32_t kPrefillChunk = 4096;

}  // namespace

// ---- slot -------------------------------------------------------------------

class FlintCacheAdapter::FlintCacheSlot final : public cache::Slot {
public:
  friend class FlintCacheAdapter;

  FlintCacheSlot(FlintCacheAdapter& adapter, cache::MutationGuard& guard,
                 std::shared_ptr<Session> session)
      : adapter_(adapter), guard_(guard), session_(std::move(session)) {}

  ~FlintCacheSlot() override { ReleaseAll(); }

  [[nodiscard]] bool IsValid() const noexcept override {
    return session_ != nullptr && !restoring && !failed;
  }

  [[nodiscard]] Session& session() const noexcept { return *session_; }

  void GuardAll() {
    for (const auto& d : adapter_.descriptors_)
      if (cache::HasRows(d.kind))
        guard_.BeforeOverwrite(d.id, 0, adapter_.max_context_);
  }
  void ReleaseAll() noexcept {
    for (const auto& d : adapter_.descriptors_)
      if (cache::HasRows(d.kind))
        guard_.BeforeRelease(d.id, 0, adapter_.max_context_);
  }
  void ClearGuard() noexcept { guard_.AfterReset(); }

  bool restoring{false};
  bool failed{false};
  Rows target{0};
  std::vector<cache::ComponentPosition> expected;
  std::vector<std::vector<std::pair<std::size_t, std::size_t>>> coverage;
  std::vector<std::byte> private_blob;
  std::mutex restore_mutex;

private:
  FlintCacheAdapter& adapter_;
  cache::MutationGuard& guard_;
  std::shared_ptr<Session> session_;
};

// ---- adapter ----------------------------------------------------------------

FlintCacheAdapter::FlintCacheAdapter(std::shared_ptr<Model> model,
                                     std::uint32_t max_context,
                                     cache::Identity identity)
    : model_(std::move(model)),
      max_context_(max_context),
      identity_(std::move(identity)) {
  if (model_ == nullptr)
    throw std::invalid_argument("flint cache adapter needs a model");
  if (identity_.empty())
    throw std::invalid_argument("flint cache identity must not be empty");
  const Config& c = model_->config();
  if (c.num_layers == 0 || c.AttentionKvDim() == 0 || model_->VocabSize() == 0)
    throw std::invalid_argument("flint model has an unusable configuration");
  vocab_ = model_->VocabSize();
  row_bytes_ = static_cast<std::size_t>(c.AttentionKvDim()) * 2u;
  private_bytes_ = kPrivateHeaderBytes + static_cast<std::size_t>(vocab_) * 4u;
  layer_count_ = c.num_layers;

  descriptors_.reserve(2ull * layer_count_ + 1ull);
  for (std::uint32_t l = 0; l < layer_count_; ++l) {
    for (std::uint32_t part = 0; part < 2u; ++part) {
      cache::ComponentDescriptor d;
      d.id =
          cache::ComponentId{static_cast<std::uint32_t>(2ull * l + part) + 1u};
      d.layout_version = kLayoutVersion;
      d.kind = cache::ComponentKind::kAppendRows;
      d.row_bytes = row_bytes_;
      d.rows_per_chunk = kRowsPerChunk;
      descriptors_.push_back(d);
    }
  }
  private_id_ =
      cache::ComponentId{static_cast<std::uint32_t>(2ull * layer_count_ + 1u)};
  cache::ComponentDescriptor p;
  p.id = private_id_;
  p.layout_version = kLayoutVersion;
  p.kind = cache::ComponentKind::kPrivateState;
  p.state_bytes = private_bytes_;
  descriptors_.push_back(p);
}

FlintCacheAdapter::FlintCacheSlot& FlintCacheAdapter::AsSlot(
    cache::Slot& slot) const {
  auto* s = dynamic_cast<FlintCacheSlot*>(&slot);
  if (s == nullptr || &s->adapter_ != this)
    throw std::invalid_argument("slot belongs to another Flint cache adapter");
  return *s;
}

const cache::ComponentDescriptor& FlintCacheAdapter::Descriptor(
    cache::ComponentId id) const {
  if (id.value == 0 || id.value > descriptors_.size())
    throw std::invalid_argument("invalid Flint component id");
  return descriptors_[id.value - 1];
}

Rows FlintCacheAdapter::RowComponent(cache::ComponentId id) const {
  const auto& d = Descriptor(id);
  if (!cache::HasRows(d.kind))
    throw std::invalid_argument("component is not a Flint row stream");
  return id.value - 1;  // layer = idx / 2, value = idx % 2
}

void FlintCacheAdapter::SerializeFrontier(const Session& session,
                                          std::span<std::byte> out,
                                          std::size_t offset) const {
  if (offset > private_bytes_ || out.size() > private_bytes_ - offset)
    throw std::invalid_argument("invalid Flint private capture range");
  if (out.empty())
    return;
  std::vector<std::byte> ser(private_bytes_);
  std::memset(ser.data(), 0, private_bytes_);
  const std::uint32_t position = session.Position();
  const auto logits = session.Logits();
  const std::uint32_t logits_valid = logits.empty() ? 0U : 1U;
  std::memcpy(ser.data() + 0, &kLayoutVersion, 4);
  std::memcpy(ser.data() + 4, &position, 4);
  std::memcpy(ser.data() + 8, &logits_valid, 4);
  std::memcpy(ser.data() + 12, &vocab_, 4);
  if (logits_valid != 0) {
    const std::size_t n =
        std::min<std::size_t>(logits.size(), vocab_) * sizeof(float);
    std::memcpy(ser.data() + kPrivateHeaderBytes, logits.data(), n);
  }
  std::memcpy(out.data(), ser.data() + offset, out.size());
}

std::vector<cache::BackingClass> FlintCacheAdapter::BackingPlan(
    std::size_t ram) const {
  // Rows and the private frontier share one class of committed 64 KiB pages
  // (as the in-tree continuation layouts): 90% of the RAM budget.
  constexpr std::size_t page = 65536, per_block = 1024, header = 4096;
  const auto budget = ram > (4ULL << 20) ? (ram - (4ULL << 20)) / 10 * 9 : 0;
  if (budget <= header)
    return {};
  const auto blocks = (budget - header) / (page + per_block);
  if (blocks == 0)
    return {};
  return {{page, blocks, header + blocks * per_block}};
}

cache::Capabilities FlintCacheAdapter::GetCapabilities() const {
  return {/*continuation=*/true, /*persistent_encoding=*/false,
          /*shared_restore=*/false};
}

std::span<const cache::ComponentDescriptor> FlintCacheAdapter::Components()
    const {
  return descriptors_;
}

cache::Identity FlintCacheAdapter::CompatibilityIdentity() const {
  return identity_;
}

std::unique_ptr<cache::Slot> FlintCacheAdapter::CreateSlot(
    cache::MutationGuard& guard) {
  std::string error;
  auto session = model_->CreateSession(max_context_, &error);
  if (session == nullptr)
    throw std::runtime_error("Failed to create Flint cache session: " + error);
  return std::make_unique<FlintCacheSlot>(*this, guard, std::move(session));
}

Session& FlintCacheAdapter::GetSession(cache::Slot& slot) {
  auto& s = AsSlot(slot);
  if (!s.IsValid())
    throw std::logic_error("Flint slot is not ready for execution");
  return s.session();
}

std::vector<cache::ComponentPosition> FlintCacheAdapter::Positions(
    const cache::Slot& slot) const {
  auto& s = AsSlot(const_cast<cache::Slot&>(slot));
  if (s.failed)
    throw std::logic_error("cannot query a failed Flint slot");
  const Rows position =
      s.restoring ? s.target : static_cast<Rows>(s.session().Position());
  std::vector<cache::ComponentPosition> p;
  p.reserve(descriptors_.size());
  for (const auto& d : descriptors_)
    p.push_back({d.id, position});
  return p;
}

std::vector<Rows> FlintCacheAdapter::PlanPrefill(const cache::Slot&, Rows first,
                                                 Rows end) const {
  if (first > end || end > max_context_)
    throw std::invalid_argument("invalid Flint prefill plan");
  std::vector<Rows> plan;
  while (first < end) {
    first += std::min<Rows>(end - first, kPrefillChunk);
    plan.push_back(first);
  }
  return plan;
}

// ---- capture ----------------------------------------------------------------

cache::Completion FlintCacheAdapter::CapturePrivate(const cache::Slot& slot,
                                                    cache::ComponentId id,
                                                    std::span<std::byte> bytes,
                                                    cache::Stream&) {
  const auto& d = Descriptor(id);
  if (d.kind != cache::ComponentKind::kPrivateState ||
      bytes.size() != private_bytes_)
    throw std::invalid_argument("incorrect Flint private buffer");
  auto& s = AsSlot(const_cast<cache::Slot&>(slot));
  if (!s.IsValid())
    throw std::logic_error("cannot read an invalid Flint slot");
  Settle(hipSuccess, "before private capture");  // settle pending forwards
  SerializeFrontier(s.session(), bytes, 0);
  return Done();
}

cache::Completion FlintCacheAdapter::CapturePrivatePiece(
    const cache::Slot& slot, cache::ComponentId id, std::size_t offset,
    std::span<std::byte> bytes, cache::Stream&) {
  const auto& d = Descriptor(id);
  if (d.kind != cache::ComponentKind::kPrivateState)
    throw std::invalid_argument("component is not private state");
  auto& s = AsSlot(const_cast<cache::Slot&>(slot));
  if (!s.IsValid())
    throw std::logic_error("cannot read an invalid Flint slot");
  Settle(hipSuccess, "before private capture");
  SerializeFrontier(s.session(), bytes, offset);
  return Done();
}

cache::Completion FlintCacheAdapter::CopyRowsOut(const cache::Slot& slot,
                                                 cache::ComponentId id,
                                                 Rows first, Rows end,
                                                 std::span<std::byte> bytes,
                                                 cache::Stream&) {
  auto& s = AsSlot(const_cast<cache::Slot&>(slot));
  if (!s.IsValid())
    throw std::logic_error("cannot read an invalid Flint slot");
  const Rows idx = RowComponent(id);
  const Rows position = static_cast<Rows>(s.session().Position());
  if (first > end || end > position ||
      bytes.size() != (end - first) * row_bytes_)
    throw std::invalid_argument("invalid Flint row capture");
  if (first == end)
    return Done();
  Settle(hipSuccess, "before row capture");
  const auto cv = model_->executor_->cache();
  const std::size_t elem =
      static_cast<std::size_t>(idx / 2u) * cv.layer_stride_elements +
      static_cast<std::size_t>(first) * cv.kv_dim;
  void* plane = (idx % 2u) == 0u ? cv.k_plane : cv.v_plane;
  void* dev = static_cast<std::byte*>(plane) + elem * 2u;
  Settle(hip::CopySnapshotToHost(bytes.data(), dev, bytes.size(), nullptr),
         "row capture");
  return Done();
}

// ---- restore ----------------------------------------------------------------

void FlintCacheAdapter::BeginRestore(
    cache::Slot& slot, std::span<const cache::ComponentPosition> positions) {
  auto& s = AsSlot(slot);
  if (s.restoring || s.failed)
    throw std::logic_error("Flint slot is not ready for a restore");
  if (positions.size() != descriptors_.size())
    throw std::invalid_argument("incomplete Flint restore positions");
  std::vector<cache::ComponentPosition> expected;
  expected.reserve(descriptors_.size());
  for (const auto& d : descriptors_) {
    if (std::ranges::count(positions, d.id, &cache::ComponentPosition::id) != 1)
      throw std::invalid_argument("missing or duplicate Flint frontier");
    expected.push_back(
        *std::ranges::find(positions, d.id, &cache::ComponentPosition::id));
  }
  const Rows target = expected.front().valid_rows;
  if (target > max_context_)
    throw std::invalid_argument("Flint frontier exceeds the context");
  for (std::size_t i = 0; i < expected.size(); ++i)
    if (expected[i].id != descriptors_[i].id ||
        expected[i].valid_rows != target)
      throw std::invalid_argument("inconsistent Flint component frontiers");
  // Guard every range that will be replaced while the previous state is still
  // readable, then disable execution by adopting the head with no logits.
  s.GuardAll();
  Settle(hipSuccess, "before restore");
  s.session().AdoptRestoredFrontier(target, nullptr, 0);
  s.expected = std::move(expected);
  s.coverage.assign(descriptors_.size(), {});
  s.private_blob.assign(private_bytes_, std::byte{0});
  s.target = target;
  s.restoring = true;
}

cache::Completion FlintCacheAdapter::CopyRowsIn(
    cache::Slot& slot, cache::ComponentId id, Rows first, Rows end,
    std::span<const std::byte> bytes, cache::Stream&) {
  auto& s = AsSlot(slot);
  if (!s.restoring || s.failed)
    throw std::logic_error("Flint load requires an unfailed restore");
  try {
    const Rows idx = RowComponent(id);
    const Rows valid = s.expected[id.value - 1].valid_rows;
    if (first > end || end > valid ||
        bytes.size() != (end - first) * row_bytes_) {
      s.failed = true;
      throw std::invalid_argument("invalid Flint row restore");
    }
    if (first < end) {
      const auto cv = model_->executor_->cache();
      const std::size_t elem =
          static_cast<std::size_t>(idx / 2u) * cv.layer_stride_elements +
          static_cast<std::size_t>(first) * cv.kv_dim;
      void* plane = (idx % 2u) == 0u ? cv.k_plane : cv.v_plane;
      void* dev = static_cast<std::byte*>(plane) + elem * 2u;
      Settle(
          hip::CopySnapshotToDevice(dev, bytes.data(), bytes.size(), nullptr),
          "row restore");
      const std::lock_guard lock(s.restore_mutex);
      s.coverage[id.value - 1].emplace_back(static_cast<std::size_t>(first),
                                            static_cast<std::size_t>(end));
    }
    return Done();
  } catch (...) {
    s.failed = true;
    throw;
  }
}

cache::Completion FlintCacheAdapter::LoadPrivate(
    cache::Slot& slot, cache::ComponentId id, std::span<const std::byte> bytes,
    cache::Stream& stream) {
  auto& s = AsSlot(slot);
  if (!s.restoring || s.failed)
    throw std::logic_error("Flint load requires an unfailed restore");
  if (Descriptor(id).kind != cache::ComponentKind::kPrivateState ||
      bytes.size() != private_bytes_) {
    s.failed = true;
    throw std::invalid_argument("incorrect Flint private buffer size");
  }
  return LoadPrivatePiece(slot, id, 0, bytes, stream);
}

cache::Completion FlintCacheAdapter::LoadPrivatePiece(
    cache::Slot& slot, cache::ComponentId id, std::size_t offset,
    std::span<const std::byte> bytes, cache::Stream&) {
  auto& s = AsSlot(slot);
  if (!s.restoring || s.failed)
    throw std::logic_error("Flint load requires an unfailed restore");
  try {
    if (Descriptor(id).kind != cache::ComponentKind::kPrivateState ||
        offset > private_bytes_ || bytes.size() > private_bytes_ - offset) {
      s.failed = true;
      throw std::invalid_argument("invalid Flint private piece");
    }
    if (!bytes.empty()) {
      std::memcpy(s.private_blob.data() + offset, bytes.data(), bytes.size());
      const std::lock_guard lock(s.restore_mutex);
      s.coverage[id.value - 1].emplace_back(offset, offset + bytes.size());
    }
    return Done();
  } catch (...) {
    s.failed = true;
    throw;
  }
}

bool FlintCacheAdapter::Validate(
    cache::Slot& slot, std::span<const cache::ComponentPosition> positions) {
  auto& s = AsSlot(slot);
  if (!s.restoring)
    throw std::logic_error("Flint validation requires an active restore");
  const auto refuse = [&] {
    s.failed = true;
    return false;
  };
  if (s.failed || positions.size() != s.expected.size())
    return refuse();
  for (std::size_t i = 0; i < s.expected.size(); ++i) {
    if (std::ranges::count(positions, s.expected[i]) != 1)
      return refuse();
    const auto& d = descriptors_[i];
    std::pair<std::size_t, std::size_t> range;
    if (d.kind == cache::ComponentKind::kPrivateState) {
      range = {0, private_bytes_};
    } else {
      const Rows lo = cache::FirstChunkRow(d, s.expected[i].valid_rows);
      range = {static_cast<std::size_t>(lo),
               static_cast<std::size_t>(s.expected[i].valid_rows)};
    }
    if (range.first < range.second &&
        !Covered(s.coverage[i], range.first, range.second))
      return refuse();
  }
  const std::uint32_t target = static_cast<std::uint32_t>(s.target);
  std::uint32_t version = 0, position = 0, logits_valid = 0, vocab = 0;
  std::memcpy(&version, s.private_blob.data() + 0, 4);
  std::memcpy(&position, s.private_blob.data() + 4, 4);
  std::memcpy(&logits_valid, s.private_blob.data() + 8, 4);
  std::memcpy(&vocab, s.private_blob.data() + 12, 4);
  if (version != kLayoutVersion || position != target || logits_valid > 1u ||
      vocab != vocab_ || (logits_valid == 0u && target != 0u))
    return refuse();
  Settle(hipSuccess, "before frontier install");
  const float* logits = logits_valid != 0u
                            ? reinterpret_cast<const float*>(
                                  s.private_blob.data() + kPrivateHeaderBytes)
                            : nullptr;
  s.session().AdoptRestoredFrontier(target, logits,
                                    logits_valid != 0u ? vocab_ : 0);
  s.restoring = false;
  s.coverage.clear();
  s.expected.clear();
  s.private_blob.clear();
  s.private_blob.shrink_to_fit();
  s.target = 0;
  return true;
}

bool FlintCacheAdapter::Invalidate(cache::Slot& slot) noexcept {
  try {
    auto& s = AsSlot(slot);
    s.ReleaseAll();
    s.session().Reset();
    s.failed = false;
    s.restoring = false;
    s.target = 0;
    s.expected.clear();
    s.coverage.clear();
    s.private_blob.clear();
    s.ClearGuard();
    return true;
  } catch (...) {
    return false;
  }
}

}  // namespace gufo::models::flint
