#include "staging/models/ling3_0/cache_adapter.hpp"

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
#include "staging/models/ling3_0/kernels/rocm/executor.hpp"

namespace gufo::models::ling3_0 {
namespace {

using cache::Rows;
using cache::TransferResult;

// Every transfer here is synchronous on the executor's default stream (the
// engine runs hipMemcpy-style copies there), so a completion is born settled.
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
        std::string("ling3 state copy: ") + what + ": " +
        hipGetErrorString(submitted != hipSuccess ? submitted : settled));
}

constexpr std::uint32_t kLayoutVersion = 1;
// Header: version, trunk position, draft position, logits_valid, vocab.
constexpr std::size_t kPrivateHeaderBytes = 20;
constexpr Rows kRowsPerChunk = 256;

}  // namespace

// ---- slot -------------------------------------------------------------------

class Ling3CacheAdapter::Ling3CacheSlot final : public cache::Slot {
public:
  friend class Ling3CacheAdapter;

  Ling3CacheSlot(Ling3CacheAdapter& adapter, cache::MutationGuard& guard,
                 std::unique_ptr<Session> session)
      : adapter_(adapter), guard_(guard), session_(std::move(session)) {}

  ~Ling3CacheSlot() override { ReleaseAll(); }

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
  Rows mtp_target{0};
  std::vector<cache::ComponentPosition> expected;
  std::vector<std::vector<std::pair<std::size_t, std::size_t>>> coverage;
  std::vector<std::byte> private_blob;
  std::mutex restore_mutex;

private:
  Ling3CacheAdapter& adapter_;
  cache::MutationGuard& guard_;
  std::unique_ptr<Session> session_;
};

// ---- adapter ----------------------------------------------------------------

Ling3CacheAdapter::Ling3CacheAdapter(std::shared_ptr<Model> model,
                                     std::uint32_t max_context,
                                     cache::Identity identity, bool use_mtp,
                                     std::uint32_t min_drafts,
                                     std::uint32_t max_drafts)
    : model_(std::move(model)),
      max_context_(max_context),
      use_mtp_(use_mtp),
      min_drafts_(min_drafts),
      max_drafts_(max_drafts),
      identity_(std::move(identity)) {
  if (model_ == nullptr)
    throw std::invalid_argument("ling3 cache adapter needs a model");
  if (identity_.empty())
    throw std::invalid_argument("ling3 cache identity must not be empty");
  const Config& c = model_->config();
  if (c.num_layers == 0 || model_->VocabSize() == 0)
    throw std::invalid_argument("ling3 model has an unusable configuration");
  vocab_ = model_->VocabSize();
  layer_count_ = c.num_layers;

  const std::size_t kv_row = static_cast<std::size_t>(c.kv_lora_rank) * 4u;
  const std::size_t kpe_row = static_cast<std::size_t>(c.rotary_dim) * 4u;
  if (kv_row == 0 || kpe_row == 0)
    throw std::invalid_argument("ling3 MLA layers have a zero row width");
  // Conv history is 3 channels x (kernel-1) taps x inner, and the recurrent
  // state one [head, d, d] matrix per KDA layer; both are fixed-size, so the
  // private blob records them per layer between header and logits.
  const std::size_t conv_bytes = static_cast<std::size_t>(3u) *
                                 (c.ssm_conv_kernel - 1u) * c.SsmInnerSize() *
                                 4u;
  const std::size_t state_bytes = static_cast<std::size_t>(c.num_heads) *
                                  c.ssm_head_dim * c.ssm_head_dim * 4u;
  kda_bytes_ = 0;
  for (std::uint32_t l = 0; l < layer_count_; ++l) {
    if (c.IsMlaLayer(l))
      continue;
    if (conv_bytes == 0 || state_bytes == 0)
      throw std::invalid_argument("ling3 KDA layers have a zero state width");
    kda_bytes_ += conv_bytes + state_bytes;
  }
  private_bytes_ =
      kPrivateHeaderBytes + kda_bytes_ + static_cast<std::size_t>(vocab_) * 4u;

  // Row components: MLA K then rope per attention layer (ascending), then the
  // draft KV and rope rows only when MTP decoding fills them: a plain
  // session never writes the draft caches, and a frontier must not claim
  // rows its cursor never advanced. The private component is last, so its
  // id indexes descriptors_.size() - 1.
  descriptors_.reserve(2ull * layer_count_ + 3ull);
  for (std::uint32_t l = 0; l < layer_count_; ++l) {
    if (!c.IsMlaLayer(l))
      continue;
    for (std::uint32_t part = 0; part < 2u; ++part) {
      row_planes_.push_back(part == 0u ? RowPlane::kMlaKv : RowPlane::kMlaKpe);
      row_layers_.push_back(l);
      row_bytes_.push_back(part == 0u ? kv_row : kpe_row);
      cache::ComponentDescriptor d;
      d.id = cache::ComponentId{
          static_cast<std::uint32_t>(descriptors_.size()) + 1u};
      d.layout_version = kLayoutVersion;
      d.kind = cache::ComponentKind::kAppendRows;
      d.row_bytes = row_bytes_.back();
      d.rows_per_chunk = kRowsPerChunk;
      descriptors_.push_back(d);
    }
  }
  if (model_->HasMtp() && use_mtp_) {
    for (std::uint32_t part = 0; part < 2u; ++part) {
      row_planes_.push_back(part == 0u ? RowPlane::kMtpKv : RowPlane::kMtpKpe);
      row_layers_.push_back(0);  // unused for the draft planes
      row_bytes_.push_back(part == 0u ? kv_row : kpe_row);
      cache::ComponentDescriptor d;
      d.id = cache::ComponentId{
          static_cast<std::uint32_t>(descriptors_.size()) + 1u};
      d.layout_version = kLayoutVersion;
      d.kind = cache::ComponentKind::kAppendRows;
      d.row_bytes = row_bytes_.back();
      d.rows_per_chunk = kRowsPerChunk;
      descriptors_.push_back(d);
    }
  }
  private_id_ =
      cache::ComponentId{static_cast<std::uint32_t>(descriptors_.size()) + 1u};
  cache::ComponentDescriptor p;
  p.id = private_id_;
  p.layout_version = kLayoutVersion;
  p.kind = cache::ComponentKind::kPrivateState;
  p.state_bytes = private_bytes_;
  descriptors_.push_back(p);
}

Ling3CacheAdapter::Ling3CacheSlot& Ling3CacheAdapter::AsSlot(
    cache::Slot& slot) const {
  auto* s = dynamic_cast<Ling3CacheSlot*>(&slot);
  if (s == nullptr || &s->adapter_ != this)
    throw std::invalid_argument("slot belongs to another Ling3 cache adapter");
  return *s;
}

const cache::ComponentDescriptor& Ling3CacheAdapter::Descriptor(
    cache::ComponentId id) const {
  if (id.value == 0 || id.value > descriptors_.size())
    throw std::invalid_argument("invalid Ling3 component id");
  return descriptors_[id.value - 1];
}

std::size_t Ling3CacheAdapter::RowComponent(cache::ComponentId id) const {
  const auto& d = Descriptor(id);
  if (!cache::HasRows(d.kind))
    throw std::invalid_argument("component is not a Ling3 row stream");
  return id.value - 1;
}

std::vector<Ling3CacheAdapter::PrivateSegment>
Ling3CacheAdapter::PrivateSegments(const Session& session) const {
  const Config& c = model_->config();
  const auto views = session.CacheViews();
  const auto logits = session.Logits();
  std::vector<PrivateSegment> segs;
  segs.reserve(2ull * layer_count_ + 2ull);
  // The header lives in a caller-side buffer; segments beyond it reference
  // either a KDA plane or the session's logit row. A frontier without logits
  // (a zero-row restore) reads them as zero through a null host pointer.
  std::size_t off = kPrivateHeaderBytes;
  for (std::uint32_t l = 0; l < layer_count_; ++l) {
    if (c.IsMlaLayer(l))
      continue;
    const std::size_t conv_bytes = static_cast<std::size_t>(3u) *
                                   (c.ssm_conv_kernel - 1u) * c.SsmInnerSize() *
                                   4u;
    const std::size_t state_bytes = static_cast<std::size_t>(c.num_heads) *
                                    c.ssm_head_dim * c.ssm_head_dim * 4u;
    segs.push_back({off, off + conv_bytes, nullptr, views.kda_conv[l]});
    off += conv_bytes;
    segs.push_back({off, off + state_bytes, nullptr, views.kda_state[l]});
    off += state_bytes;
  }
  segs.push_back(
      {off, off + static_cast<std::size_t>(vocab_) * 4u,
       logits.empty() ? nullptr : static_cast<const void*>(logits.data()),
       nullptr});
  return segs;
}

void Ling3CacheAdapter::SerializeFrontier(const Session& session,
                                          std::span<std::byte> out,
                                          std::size_t offset) const {
  if (offset > private_bytes_ || out.size() > private_bytes_ - offset)
    throw std::invalid_argument("invalid Ling3 private capture range");
  if (out.empty())
    return;
  const std::uint32_t position = session.Position();
  const std::uint32_t mtp_position = session.MTPPosition();
  // An empty frontier carries no logits: the reader treats it as "feed the
  // prompt next" instead of sampling stale scratch.
  const std::uint32_t logits_valid = position == 0U ? 0U : 1U;
  std::byte header[kPrivateHeaderBytes];
  std::memcpy(header + 0, &kLayoutVersion, 4);
  std::memcpy(header + 4, &position, 4);
  std::memcpy(header + 8, &mtp_position, 4);
  std::memcpy(header + 12, &logits_valid, 4);
  std::memcpy(header + 16, &vocab_, 4);
  const auto segs = PrivateSegments(session);
  const std::size_t first = offset;
  const std::size_t last = offset + out.size();
  for (const auto& seg : segs) {
    const std::size_t a = std::max(seg.start, first);
    const std::size_t b = std::min(seg.end, last);
    if (a >= b)
      continue;
    std::byte* dst = out.data() + (a - offset);
    if (seg.host != nullptr) {
      std::memcpy(dst,
                  static_cast<const std::byte*>(seg.host) + (a - seg.start),
                  b - a);
    } else if (seg.device != nullptr) {
      Settle(hip::CopySnapshotToHost(
                 dst, static_cast<std::byte*>(seg.device) + (a - seg.start),
                 b - a, nullptr),
             "private capture");
    } else {
      std::memset(dst, 0, b - a);
    }
  }
  // The header precedes the segments.
  if (first < kPrivateHeaderBytes) {
    const std::size_t a = first;
    const std::size_t b = std::min<std::size_t>(kPrivateHeaderBytes, last);
    std::memcpy(out.data(), header + a, b - a);
  }
}

std::vector<cache::BackingClass> Ling3CacheAdapter::BackingPlan(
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

cache::Capabilities Ling3CacheAdapter::GetCapabilities() const {
  return {/*continuation=*/true, /*persistent_encoding=*/false,
          /*shared_restore=*/false};
}

std::span<const cache::ComponentDescriptor> Ling3CacheAdapter::Components()
    const {
  return descriptors_;
}

cache::Identity Ling3CacheAdapter::CompatibilityIdentity() const {
  return identity_;
}

std::unique_ptr<cache::Slot> Ling3CacheAdapter::CreateSlot(
    cache::MutationGuard& guard) {
  std::string error;
  auto session = model_->CreateSession(max_context_, &error);
  if (session == nullptr)
    throw std::runtime_error("Failed to create Ling3 cache session: " + error);
  // MTP speculation is a per-session decode property; the draft row caches
  // are components regardless, so a slot restored with drafts disabled still
  // matches the component set the artifact forced.
  session->SetMtpEnabled(use_mtp_);
  session->SetDraftLimits(min_drafts_, max_drafts_);
  return std::make_unique<Ling3CacheSlot>(*this, guard, std::move(session));
}

Session& Ling3CacheAdapter::GetSession(cache::Slot& slot) {
  auto& s = AsSlot(slot);
  if (!s.IsValid())
    throw std::logic_error("Ling3 slot is not ready for execution");
  return s.session();
}

std::vector<cache::ComponentPosition> Ling3CacheAdapter::Positions(
    const cache::Slot& slot) const {
  auto& s = AsSlot(const_cast<cache::Slot&>(slot));
  if (s.failed)
    throw std::logic_error("cannot query a failed Ling3 slot");
  if (s.restoring)
    return s.expected;
  std::vector<cache::ComponentPosition> p;
  p.reserve(descriptors_.size());
  for (std::size_t i = 0; i < descriptors_.size(); ++i) {
    Rows rows = 0;
    if (i + 1 < descriptors_.size()) {
      const RowPlane plane = row_planes_[i];
      rows = plane == RowPlane::kMtpKv || plane == RowPlane::kMtpKpe
                 ? static_cast<Rows>(s.session().MTPPosition())
                 : static_cast<Rows>(s.session().Position());
    } else {
      rows = static_cast<Rows>(s.session().Position());
    }
    p.push_back({descriptors_[i].id, rows});
  }
  return p;
}

std::vector<Rows> Ling3CacheAdapter::PlanPrefill(const cache::Slot&, Rows first,
                                                 Rows end) const {
  if (first > end || end > max_context_)
    throw std::invalid_argument("invalid Ling3 prefill plan");
  std::vector<Rows> plan;
  while (first < end) {
    first += std::min<Rows>(end - first, rocm::Executor::kPrefillChunkRows);
    plan.push_back(first);
  }
  return plan;
}

// ---- capture ----------------------------------------------------------------

void* Ling3CacheAdapter::RowPlaneBase(const Session::SessionCacheViews& cv,
                                      int plane, std::size_t layer) {
  switch (static_cast<RowPlane>(plane)) {
    case RowPlane::kMlaKv:
      return layer < cv.mla_kv.size() ? cv.mla_kv[layer] : nullptr;
    case RowPlane::kMlaKpe:
      return layer < cv.mla_kpe.size() ? cv.mla_kpe[layer] : nullptr;
    case RowPlane::kMtpKv:
      return cv.mtp_kv;
    case RowPlane::kMtpKpe:
      return cv.mtp_kpe;
  }
  return nullptr;
}

bool Ling3CacheAdapter::IsDraftComponent(int plane) {
  const RowPlane p = static_cast<RowPlane>(plane);
  return p == RowPlane::kMtpKv || p == RowPlane::kMtpKpe;
}

cache::Completion Ling3CacheAdapter::CapturePrivate(const cache::Slot& slot,
                                                    cache::ComponentId id,
                                                    std::span<std::byte> bytes,
                                                    cache::Stream&) {
  const auto& d = Descriptor(id);
  if (d.kind != cache::ComponentKind::kPrivateState ||
      bytes.size() != private_bytes_)
    throw std::invalid_argument("incorrect Ling3 private buffer");
  auto& s = AsSlot(const_cast<cache::Slot&>(slot));
  if (!s.IsValid())
    throw std::logic_error("cannot read an invalid Ling3 slot");
  Settle(hipSuccess, "before private capture");  // settle pending forwards
  SerializeFrontier(s.session(), bytes, 0);
  return Done();
}

cache::Completion Ling3CacheAdapter::CapturePrivatePiece(
    const cache::Slot& slot, cache::ComponentId id, std::size_t offset,
    std::span<std::byte> bytes, cache::Stream&) {
  const auto& d = Descriptor(id);
  if (d.kind != cache::ComponentKind::kPrivateState)
    throw std::invalid_argument("component is not private state");
  auto& s = AsSlot(const_cast<cache::Slot&>(slot));
  if (!s.IsValid())
    throw std::logic_error("cannot read an invalid Ling3 slot");
  Settle(hipSuccess, "before private capture");
  SerializeFrontier(s.session(), bytes, offset);
  return Done();
}

cache::Completion Ling3CacheAdapter::CopyRowsOut(const cache::Slot& slot,
                                                 cache::ComponentId id,
                                                 Rows first, Rows end,
                                                 std::span<std::byte> bytes,
                                                 cache::Stream&) {
  auto& s = AsSlot(const_cast<cache::Slot&>(slot));
  if (!s.IsValid())
    throw std::logic_error("cannot read an invalid Ling3 slot");
  const std::size_t idx = RowComponent(id);
  const std::size_t rb = row_bytes_[idx];
  const Rows position = IsDraftComponent(static_cast<int>(row_planes_[idx]))
                            ? static_cast<Rows>(s.session().MTPPosition())
                            : static_cast<Rows>(s.session().Position());
  if (first > end || end > position || bytes.size() != (end - first) * rb)
    throw std::invalid_argument(
        "invalid Ling3 row capture first=" + std::to_string(first) + " end=" +
        std::to_string(end) + " position=" + std::to_string(position) +
        " rb=" + std::to_string(rb) + " bytes=" + std::to_string(bytes.size()) +
        " idx=" + std::to_string(idx) +
        " plane=" + std::to_string(static_cast<int>(row_planes_[idx])));
  if (first == end)
    return Done();
  Settle(hipSuccess, "before row capture");
  const auto cv = s.session().CacheViews();
  void* plane =
      RowPlaneBase(cv, static_cast<int>(row_planes_[idx]), row_layers_[idx]);
  if (plane == nullptr)
    throw std::invalid_argument("null Ling3 row plane");
  void* dev =
      static_cast<std::byte*>(plane) + static_cast<std::size_t>(first) * rb;
  Settle(hip::CopySnapshotToHost(bytes.data(), dev, bytes.size(), nullptr),
         "row capture");
  return Done();
}

// ---- restore ----------------------------------------------------------------

void Ling3CacheAdapter::BeginRestore(
    cache::Slot& slot, std::span<const cache::ComponentPosition> positions) {
  auto& s = AsSlot(slot);
  if (s.restoring || s.failed)
    throw std::logic_error("Ling3 slot is not ready for a restore");
  if (positions.size() != descriptors_.size())
    throw std::invalid_argument("incomplete Ling3 restore positions");
  std::vector<cache::ComponentPosition> expected;
  expected.reserve(descriptors_.size());
  for (const auto& d : descriptors_) {
    if (std::ranges::count(positions, d.id, &cache::ComponentPosition::id) != 1)
      throw std::invalid_argument("missing or duplicate Ling3 frontier");
    expected.push_back(
        *std::ranges::find(positions, d.id, &cache::ComponentPosition::id));
  }
  const Rows target = expected.back().valid_rows;  // private component
  if (target > max_context_)
    throw std::invalid_argument("Ling3 frontier exceeds the context");
  Rows mtp = 0;
  for (std::size_t i = 0; i < expected.size(); ++i) {
    if (expected[i].id != descriptors_[i].id)
      throw std::invalid_argument("inconsistent Ling3 component frontiers");
    if (i + 1 == expected.size() || !cache::HasRows(descriptors_[i].kind))
      continue;
    if (IsDraftComponent(static_cast<int>(row_planes_[i]))) {
      if (expected[i].valid_rows > target)
        throw std::invalid_argument("Ling3 draft frontier passes the trunk");
      mtp = expected[i].valid_rows;
    } else if (expected[i].valid_rows != target) {
      throw std::invalid_argument("inconsistent Ling3 component frontiers");
    }
  }
  // Guard every range that will be replaced while the previous state is still
  // readable, then disable execution by adopting the head with no logits.
  s.GuardAll();
  Settle(hipSuccess, "before restore");
  s.session().AdoptRestoredFrontier(target, mtp, nullptr, 0);
  s.expected = std::move(expected);
  s.coverage.assign(descriptors_.size(), {});
  s.private_blob.assign(private_bytes_, std::byte{0});
  s.target = target;
  s.mtp_target = mtp;
  s.restoring = true;
}

cache::Completion Ling3CacheAdapter::CopyRowsIn(
    cache::Slot& slot, cache::ComponentId id, Rows first, Rows end,
    std::span<const std::byte> bytes, cache::Stream&) {
  auto& s = AsSlot(slot);
  if (!s.restoring || s.failed)
    throw std::logic_error("Ling3 load requires an unfailed restore");
  try {
    const std::size_t idx = RowComponent(id);
    const std::size_t rb = row_bytes_[idx];
    const Rows valid = s.expected[id.value - 1].valid_rows;
    if (first > end || end > valid || bytes.size() != (end - first) * rb) {
      s.failed = true;
      throw std::invalid_argument("invalid Ling3 row restore");
    }
    if (first < end) {
      const auto cv = s.session().CacheViews();
      void* plane = RowPlaneBase(cv, static_cast<int>(row_planes_[idx]),
                                 row_layers_[idx]);
      if (plane == nullptr) {
        s.failed = true;
        throw std::invalid_argument("invalid Ling3 row restore");
      }
      void* dev =
          static_cast<std::byte*>(plane) + static_cast<std::size_t>(first) * rb;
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

cache::Completion Ling3CacheAdapter::LoadPrivate(
    cache::Slot& slot, cache::ComponentId id, std::span<const std::byte> bytes,
    cache::Stream& stream) {
  auto& s = AsSlot(slot);
  if (!s.restoring || s.failed)
    throw std::logic_error("Ling3 load requires an unfailed restore");
  if (Descriptor(id).kind != cache::ComponentKind::kPrivateState ||
      bytes.size() != private_bytes_) {
    s.failed = true;
    throw std::invalid_argument("incorrect Ling3 private buffer size");
  }
  return LoadPrivatePiece(slot, id, 0, bytes, stream);
}

cache::Completion Ling3CacheAdapter::LoadPrivatePiece(
    cache::Slot& slot, cache::ComponentId id, std::size_t offset,
    std::span<const std::byte> bytes, cache::Stream&) {
  auto& s = AsSlot(slot);
  if (!s.restoring || s.failed)
    throw std::logic_error("Ling3 load requires an unfailed restore");
  try {
    if (Descriptor(id).kind != cache::ComponentKind::kPrivateState ||
        offset > private_bytes_ || bytes.size() > private_bytes_ - offset) {
      s.failed = true;
      throw std::invalid_argument("invalid Ling3 private piece");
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

bool Ling3CacheAdapter::Validate(
    cache::Slot& slot, std::span<const cache::ComponentPosition> positions) {
  auto& s = AsSlot(slot);
  if (!s.restoring)
    throw std::logic_error("Ling3 validation requires an active restore");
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
      // The blob carries the KDA history, so every byte must be present.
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
  std::uint32_t version = 0, position = 0, mtp_position = 0, logits_valid = 0,
                vocab = 0;
  std::memcpy(&version, s.private_blob.data() + 0, 4);
  std::memcpy(&position, s.private_blob.data() + 4, 4);
  std::memcpy(&mtp_position, s.private_blob.data() + 8, 4);
  std::memcpy(&logits_valid, s.private_blob.data() + 12, 4);
  std::memcpy(&vocab, s.private_blob.data() + 16, 4);
  if (version != kLayoutVersion || position != target ||
      mtp_position != static_cast<std::uint32_t>(s.mtp_target) ||
      logits_valid > 1u || vocab != vocab_ ||
      (logits_valid == 0u) != (target == 0u))
    return refuse();
  // Install the fixed-size KDA planes from the blob, then publish the head.
  // Every byte they need arrived with the private component, so a mid-copy
  // failure only latches the slot as failed; the runner falls back to a full
  // prefill.
  try {
    Settle(hipSuccess, "before frontier install");
    const auto cv = s.session().CacheViews();
    const Config& c = model_->config();
    std::size_t off = kPrivateHeaderBytes;
    for (std::uint32_t l = 0; l < layer_count_; ++l) {
      if (c.IsMlaLayer(l))
        continue;
      const std::size_t conv_bytes = static_cast<std::size_t>(3u) *
                                     (c.ssm_conv_kernel - 1u) *
                                     c.SsmInnerSize() * 4u;
      const std::size_t state_bytes = static_cast<std::size_t>(c.num_heads) *
                                      c.ssm_head_dim * c.ssm_head_dim * 4u;
      if (cv.kda_conv[l] == nullptr || cv.kda_state[l] == nullptr)
        throw std::logic_error("ling3 slot lost its KDA planes");
      Settle(
          hip::CopySnapshotToDevice(cv.kda_conv[l], s.private_blob.data() + off,
                                    conv_bytes, nullptr),
          "conv restore");
      off += conv_bytes;
      Settle(hip::CopySnapshotToDevice(cv.kda_state[l],
                                       s.private_blob.data() + off, state_bytes,
                                       nullptr),
             "state restore");
      off += state_bytes;
    }
    const float* logits =
        logits_valid != 0u
            ? reinterpret_cast<const float*>(s.private_blob.data() + off)
            : nullptr;
    s.session().AdoptRestoredFrontier(target, s.mtp_target, logits,
                                      logits_valid != 0u ? vocab_ : 0);
  } catch (...) {
    return refuse();
  }
  s.restoring = false;
  s.coverage.clear();
  s.expected.clear();
  s.private_blob.clear();
  s.private_blob.shrink_to_fit();
  s.target = 0;
  s.mtp_target = 0;
  return true;
}

bool Ling3CacheAdapter::Invalidate(cache::Slot& slot) noexcept {
  try {
    auto& s = AsSlot(slot);
    s.ReleaseAll();
    s.session().Reset();
    s.failed = false;
    s.restoring = false;
    s.target = 0;
    s.mtp_target = 0;
    s.expected.clear();
    s.coverage.clear();
    s.private_blob.clear();
    s.ClearGuard();
    return true;
  } catch (...) {
    return false;
  }
}

}  // namespace gufo::models::ling3_0
