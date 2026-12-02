#include "staging/models/qwen36_a3b/cache_adapter.hpp"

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

namespace gufo::models::qwen36_a3b {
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
        std::string("qwen36 state copy: ") + what + ": " +
        hipGetErrorString(submitted != hipSuccess ? submitted : settled));
}

constexpr std::uint32_t kLayoutVersion = 1;
// Header: version, trunk position, draft position, logits_valid, vocab.
constexpr std::size_t kPrivateHeaderBytes = 20;
constexpr Rows kRowsPerChunk = 256;

}  // namespace

// ---- slot -------------------------------------------------------------------

class Qwen36A3BCacheAdapter::Qwen36CacheSlot final : public cache::Slot {
public:
  friend class Qwen36A3BCacheAdapter;

  Qwen36CacheSlot(Qwen36A3BCacheAdapter& adapter, cache::MutationGuard& guard,
                  std::unique_ptr<Session> session)
      : adapter_(adapter), guard_(guard), session_(std::move(session)) {}

  ~Qwen36CacheSlot() override { ReleaseAll(); }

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
  Qwen36A3BCacheAdapter& adapter_;
  cache::MutationGuard& guard_;
  std::unique_ptr<Session> session_;
};

// ---- adapter ----------------------------------------------------------------

Qwen36A3BCacheAdapter::Qwen36A3BCacheAdapter(std::shared_ptr<Model> model,
                                             std::uint32_t max_context,
                                             cache::Identity identity,
                                             bool use_mtp,
                                             std::uint32_t min_drafts,
                                             std::uint32_t max_drafts)
    : model_(std::move(model)),
      max_context_(max_context),
      use_mtp_(use_mtp),
      min_drafts_(min_drafts),
      max_drafts_(max_drafts),
      identity_(std::move(identity)) {
  if (model_ == nullptr)
    throw std::invalid_argument("qwen36 cache adapter needs a model");
  if (identity_.empty())
    throw std::invalid_argument("qwen36 cache identity must not be empty");
  const Config& c = model_->config();
  if (c.num_layers == 0 || model_->VocabSize() == 0)
    throw std::invalid_argument("qwen36 model has an unusable configuration");
  vocab_ = model_->VocabSize();
  has_mtp_ = model_->HasMtp();

  kv_row_bytes_ = static_cast<std::size_t>(c.num_kv_heads) * c.head_dim * 4u;
  // Conv history is (kernel-1) taps over the 2k+v projected channels, and the
  // recurrent state one [head, d, d] matrix per GDN layer; both are fixed
  // size, so the private blob records them per layer between the header and
  // the logits, with the draft hidden vector in front of the logits when the
  // artifact ships the MTP block.
  history_row_bytes_ = static_cast<std::size_t>(c.ssm_conv_kernel - 1u) *
                       c.SsmConvChannels() * 4u;
  state_row_bytes_ = static_cast<std::size_t>(c.ssm_num_v_heads) *
                     c.ssm_head_dim * c.ssm_head_dim * 4u;
  hidden_bytes_ = has_mtp_ ? static_cast<std::size_t>(c.hidden_size) * 4u : 0u;
  if (kv_row_bytes_ == 0)
    throw std::invalid_argument("qwen36 attention layers have a zero row");
  gdn_bytes_ = 0;
  for (std::uint32_t l = 0; l < c.num_layers; ++l) {
    if (!c.IsLinearLayer(l))
      continue;
    if (history_row_bytes_ == 0 || state_row_bytes_ == 0)
      throw std::invalid_argument("qwen36 GDN layers have a zero state width");
    gdn_bytes_ += history_row_bytes_ + state_row_bytes_;
  }
  private_bytes_ = kPrivateHeaderBytes + gdn_bytes_ + hidden_bytes_ +
                   static_cast<std::size_t>(vocab_) * 4u;

  // Row components: K then V per full-attention layer (ascending), then the
  // draft K and V rows when the artifact ships the MTP block. The private
  // component is last, so its id indexes descriptors_.size() - 1.
  descriptors_.reserve(2ull * c.num_layers + 3ull);
  for (std::uint32_t l = 0; l < c.num_layers; ++l) {
    if (c.IsLinearLayer(l))
      continue;
    for (std::uint32_t part = 0; part < 2u; ++part) {
      row_planes_.push_back(part == 0u ? RowPlane::kTrunkK : RowPlane::kTrunkV);
      row_layers_.push_back(l);
      row_bytes_.push_back(kv_row_bytes_);
      cache::ComponentDescriptor d;
      d.id = cache::ComponentId{
          static_cast<std::uint32_t>(descriptors_.size()) + 1u};
      d.layout_version = kLayoutVersion;
      d.kind = cache::ComponentKind::kAppendRows;
      d.row_bytes = kv_row_bytes_;
      d.rows_per_chunk = kRowsPerChunk;
      descriptors_.push_back(d);
    }
  }
  // The draft pair exists only when MTP decoding fills it: a plain session
  // never advances the draft cursor, so its rows must not enter a frontier.
  if (has_mtp_ && use_mtp_) {
    for (std::uint32_t part = 0; part < 2u; ++part) {
      row_planes_.push_back(part == 0u ? RowPlane::kMtpK : RowPlane::kMtpV);
      row_layers_.push_back(0);  // unused for the draft pair
      row_bytes_.push_back(kv_row_bytes_);
      cache::ComponentDescriptor d;
      d.id = cache::ComponentId{
          static_cast<std::uint32_t>(descriptors_.size()) + 1u};
      d.layout_version = kLayoutVersion;
      d.kind = cache::ComponentKind::kAppendRows;
      d.row_bytes = kv_row_bytes_;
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

Qwen36A3BCacheAdapter::Qwen36CacheSlot& Qwen36A3BCacheAdapter::AsSlot(
    cache::Slot& slot) const {
  auto* s = dynamic_cast<Qwen36CacheSlot*>(&slot);
  if (s == nullptr || &s->adapter_ != this)
    throw std::invalid_argument(
        "slot belongs to another Qwen3.6 cache adapter");
  return *s;
}

const cache::ComponentDescriptor& Qwen36A3BCacheAdapter::Descriptor(
    cache::ComponentId id) const {
  if (id.value == 0 || id.value > descriptors_.size())
    throw std::invalid_argument("invalid qwen36 component id");
  return descriptors_[id.value - 1];
}

std::size_t Qwen36A3BCacheAdapter::RowComponent(cache::ComponentId id) const {
  const auto& d = Descriptor(id);
  if (!cache::HasRows(d.kind))
    throw std::invalid_argument("component is not a qwen36 row stream");
  return id.value - 1;
}

std::vector<Qwen36A3BCacheAdapter::PrivateSegment>
Qwen36A3BCacheAdapter::PrivateSegments(const Session& session) const {
  const Config& c = model_->config();
  const auto views = session.CacheViews();
  const auto logits = session.Logits();
  std::vector<PrivateSegment> segs;
  segs.reserve(c.num_layers + 3ull);
  // The header lives in a caller-side buffer; segments beyond it reference
  // either a GDN plane, the draft hidden row, or the session's logit row. A
  // frontier without logits (a zero-row restore) reads them as zero through
  // a null host pointer.
  std::size_t off = kPrivateHeaderBytes;
  for (std::uint32_t l = 0; l < c.num_layers; ++l) {
    if (!c.IsLinearLayer(l))
      continue;
    segs.push_back(
        {off, off + history_row_bytes_, nullptr, views.gdn_history[l]});
    off += history_row_bytes_;
    segs.push_back({off, off + state_row_bytes_, nullptr, views.gdn_state[l]});
    off += state_row_bytes_;
  }
  if (has_mtp_) {
    segs.push_back({off, off + hidden_bytes_, nullptr, views.mtp_prev_hidden});
    off += hidden_bytes_;
  }
  segs.push_back(
      {off, off + static_cast<std::size_t>(vocab_) * 4u,
       logits.empty() ? nullptr : static_cast<const void*>(logits.data()),
       nullptr});
  return segs;
}

void Qwen36A3BCacheAdapter::SerializeFrontier(const Session& session,
                                              std::span<std::byte> out,
                                              std::size_t offset) const {
  if (offset > private_bytes_ || out.size() > private_bytes_ - offset)
    throw std::invalid_argument("invalid qwen36 private capture range");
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

std::vector<cache::BackingClass> Qwen36A3BCacheAdapter::BackingPlan(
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

cache::Capabilities Qwen36A3BCacheAdapter::GetCapabilities() const {
  return {/*continuation=*/true, /*persistent_encoding=*/false,
          /*shared_restore=*/false};
}

std::span<const cache::ComponentDescriptor> Qwen36A3BCacheAdapter::Components()
    const {
  return descriptors_;
}

cache::Identity Qwen36A3BCacheAdapter::CompatibilityIdentity() const {
  return identity_;
}

std::unique_ptr<cache::Slot> Qwen36A3BCacheAdapter::CreateSlot(
    cache::MutationGuard& guard) {
  std::string error;
  auto session = model_->CreateSession(max_context_, &error);
  if (session == nullptr)
    throw std::runtime_error("Failed to create qwen36 cache session: " + error);
  // MTP speculation is a per-session decode property; the draft row caches
  // are components regardless, so a slot restored with drafts disabled still
  // matches the component set the artifact forced.
  session->SetMtpEnabled(use_mtp_);
  session->SetDraftLimits(min_drafts_, max_drafts_);
  return std::make_unique<Qwen36CacheSlot>(*this, guard, std::move(session));
}

Session& Qwen36A3BCacheAdapter::GetSession(cache::Slot& slot) {
  auto& s = AsSlot(slot);
  if (!s.IsValid())
    throw std::logic_error("qwen36 slot is not ready for execution");
  return s.session();
}

std::vector<cache::ComponentPosition> Qwen36A3BCacheAdapter::Positions(
    const cache::Slot& slot) const {
  auto& s = AsSlot(const_cast<cache::Slot&>(slot));
  if (s.failed)
    throw std::logic_error("cannot query a failed qwen36 slot");
  if (s.restoring)
    return s.expected;
  std::vector<cache::ComponentPosition> p;
  p.reserve(descriptors_.size());
  for (std::size_t i = 0; i < descriptors_.size(); ++i) {
    Rows rows = 0;
    if (i + 1 < descriptors_.size()) {
      rows = IsDraftComponent(static_cast<int>(row_planes_[i]))
                 ? static_cast<Rows>(s.session().MTPPosition())
                 : static_cast<Rows>(s.session().Position());
    } else {
      rows = static_cast<Rows>(s.session().Position());
    }
    p.push_back({descriptors_[i].id, rows});
  }
  return p;
}

std::vector<Rows> Qwen36A3BCacheAdapter::PlanPrefill(const cache::Slot&,
                                                     Rows first,
                                                     Rows end) const {
  if (first > end || end > max_context_)
    throw std::invalid_argument("invalid qwen36 prefill plan");
  const Rows chunk = std::max<Rows>(1, model_->PrefillChunk());
  std::vector<Rows> plan;
  while (first < end) {
    first += std::min<Rows>(end - first, chunk);
    plan.push_back(first);
  }
  return plan;
}

// ---- capture ----------------------------------------------------------------

void* Qwen36A3BCacheAdapter::RowPlaneBase(const Session::SessionCacheViews& cv,
                                          int plane, std::size_t layer) {
  switch (static_cast<RowPlane>(plane)) {
    case RowPlane::kTrunkK:
      return layer < cv.k_cache.size() ? cv.k_cache[layer] : nullptr;
    case RowPlane::kTrunkV:
      return layer < cv.v_cache.size() ? cv.v_cache[layer] : nullptr;
    case RowPlane::kMtpK:
      return cv.mtp_k;
    case RowPlane::kMtpV:
      return cv.mtp_v;
  }
  return nullptr;
}

bool Qwen36A3BCacheAdapter::IsDraftComponent(int plane) {
  const RowPlane p = static_cast<RowPlane>(plane);
  return p == RowPlane::kMtpK || p == RowPlane::kMtpV;
}

cache::Completion Qwen36A3BCacheAdapter::CapturePrivate(
    const cache::Slot& slot, cache::ComponentId id, std::span<std::byte> bytes,
    cache::Stream&) {
  const auto& d = Descriptor(id);
  if (d.kind != cache::ComponentKind::kPrivateState ||
      bytes.size() != private_bytes_)
    throw std::invalid_argument("incorrect qwen36 private buffer");
  auto& s = AsSlot(const_cast<cache::Slot&>(slot));
  if (!s.IsValid())
    throw std::logic_error("cannot read an invalid qwen36 slot");
  Settle(hipSuccess, "before private capture");  // settle pending forwards
  SerializeFrontier(s.session(), bytes, 0);
  return Done();
}

cache::Completion Qwen36A3BCacheAdapter::CapturePrivatePiece(
    const cache::Slot& slot, cache::ComponentId id, std::size_t offset,
    std::span<std::byte> bytes, cache::Stream&) {
  const auto& d = Descriptor(id);
  if (d.kind != cache::ComponentKind::kPrivateState)
    throw std::invalid_argument("component is not private state");
  auto& s = AsSlot(const_cast<cache::Slot&>(slot));
  if (!s.IsValid())
    throw std::logic_error("cannot read an invalid qwen36 slot");
  Settle(hipSuccess, "before private capture");
  SerializeFrontier(s.session(), bytes, offset);
  return Done();
}

cache::Completion Qwen36A3BCacheAdapter::CopyRowsOut(const cache::Slot& slot,
                                                     cache::ComponentId id,
                                                     Rows first, Rows end,
                                                     std::span<std::byte> bytes,
                                                     cache::Stream&) {
  auto& s = AsSlot(const_cast<cache::Slot&>(slot));
  if (!s.IsValid())
    throw std::logic_error("cannot read an invalid qwen36 slot");
  const std::size_t idx = RowComponent(id);
  const std::size_t rb = row_bytes_[idx];
  const Rows position = IsDraftComponent(static_cast<int>(row_planes_[idx]))
                            ? static_cast<Rows>(s.session().MTPPosition())
                            : static_cast<Rows>(s.session().Position());
  if (first > end || end > position || bytes.size() != (end - first) * rb)
    throw std::invalid_argument("invalid qwen36 row capture");
  if (first == end)
    return Done();
  Settle(hipSuccess, "before row capture");
  const auto cv = s.session().CacheViews();
  void* plane =
      RowPlaneBase(cv, static_cast<int>(row_planes_[idx]), row_layers_[idx]);
  if (plane == nullptr)
    throw std::invalid_argument("invalid qwen36 row capture");
  void* dev =
      static_cast<std::byte*>(plane) + static_cast<std::size_t>(first) * rb;
  Settle(hip::CopySnapshotToHost(bytes.data(), dev, bytes.size(), nullptr),
         "row capture");
  return Done();
}

// ---- restore ----------------------------------------------------------------

void Qwen36A3BCacheAdapter::BeginRestore(
    cache::Slot& slot, std::span<const cache::ComponentPosition> positions) {
  auto& s = AsSlot(slot);
  if (s.restoring || s.failed)
    throw std::logic_error("qwen36 slot is not ready for a restore");
  if (positions.size() != descriptors_.size())
    throw std::invalid_argument("incomplete qwen36 restore positions");
  std::vector<cache::ComponentPosition> expected;
  expected.reserve(descriptors_.size());
  for (const auto& d : descriptors_) {
    if (std::ranges::count(positions, d.id, &cache::ComponentPosition::id) != 1)
      throw std::invalid_argument("missing or duplicate qwen36 frontier");
    expected.push_back(
        *std::ranges::find(positions, d.id, &cache::ComponentPosition::id));
  }
  const Rows target = expected.back().valid_rows;  // private component
  if (target > max_context_)
    throw std::invalid_argument("qwen36 frontier exceeds the context");
  Rows mtp = 0;
  for (std::size_t i = 0; i < expected.size(); ++i) {
    if (expected[i].id != descriptors_[i].id)
      throw std::invalid_argument("inconsistent qwen36 component frontiers");
    if (i + 1 == expected.size() || !cache::HasRows(descriptors_[i].kind))
      continue;
    if (IsDraftComponent(static_cast<int>(row_planes_[i]))) {
      if (expected[i].valid_rows > target)
        throw std::invalid_argument("qwen36 draft frontier passes the trunk");
      mtp = expected[i].valid_rows;
    } else if (expected[i].valid_rows != target) {
      throw std::invalid_argument("inconsistent qwen36 component frontiers");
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

cache::Completion Qwen36A3BCacheAdapter::CopyRowsIn(
    cache::Slot& slot, cache::ComponentId id, Rows first, Rows end,
    std::span<const std::byte> bytes, cache::Stream&) {
  auto& s = AsSlot(slot);
  if (!s.restoring || s.failed)
    throw std::logic_error("qwen36 load requires an unfailed restore");
  try {
    const std::size_t idx = RowComponent(id);
    const std::size_t rb = row_bytes_[idx];
    const Rows valid = s.expected[id.value - 1].valid_rows;
    if (first > end || end > valid || bytes.size() != (end - first) * rb) {
      s.failed = true;
      throw std::invalid_argument("invalid qwen36 row restore");
    }
    if (first < end) {
      const auto cv = s.session().CacheViews();
      void* plane = RowPlaneBase(cv, static_cast<int>(row_planes_[idx]),
                                 row_layers_[idx]);
      if (plane == nullptr) {
        s.failed = true;
        throw std::invalid_argument("invalid qwen36 row restore");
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

cache::Completion Qwen36A3BCacheAdapter::LoadPrivate(
    cache::Slot& slot, cache::ComponentId id, std::span<const std::byte> bytes,
    cache::Stream& stream) {
  auto& s = AsSlot(slot);
  if (!s.restoring || s.failed)
    throw std::logic_error("qwen36 load requires an unfailed restore");
  if (Descriptor(id).kind != cache::ComponentKind::kPrivateState ||
      bytes.size() != private_bytes_) {
    s.failed = true;
    throw std::invalid_argument("incorrect qwen36 private buffer size");
  }
  return LoadPrivatePiece(slot, id, 0, bytes, stream);
}

cache::Completion Qwen36A3BCacheAdapter::LoadPrivatePiece(
    cache::Slot& slot, cache::ComponentId id, std::size_t offset,
    std::span<const std::byte> bytes, cache::Stream&) {
  auto& s = AsSlot(slot);
  if (!s.restoring || s.failed)
    throw std::logic_error("qwen36 load requires an unfailed restore");
  try {
    if (Descriptor(id).kind != cache::ComponentKind::kPrivateState ||
        offset > private_bytes_ || bytes.size() > private_bytes_ - offset) {
      s.failed = true;
      throw std::invalid_argument("invalid qwen36 private piece");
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

bool Qwen36A3BCacheAdapter::Validate(
    cache::Slot& slot, std::span<const cache::ComponentPosition> positions) {
  auto& s = AsSlot(slot);
  if (!s.restoring)
    throw std::logic_error("qwen36 validation requires an active restore");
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
      // The blob carries the GDN history, so every byte must be present.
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
  // Install the fixed-size GDN planes and draft hidden vector from the blob,
  // settle the derived FP16 KV mirrors over the already-restored FP32 rows,
  // then publish the head. Every byte they need arrived with the private
  // component, so a mid-copy failure only latches the slot as failed; the
  // runner falls back to a full prefill.
  try {
    Settle(hipSuccess, "before frontier install");
    const auto cv = s.session().CacheViews();
    const Config& c = model_->config();
    std::size_t off = kPrivateHeaderBytes;
    for (std::uint32_t l = 0; l < c.num_layers; ++l) {
      if (!c.IsLinearLayer(l))
        continue;
      if (cv.gdn_history[l] == nullptr || cv.gdn_state[l] == nullptr)
        throw std::logic_error("qwen36 slot lost its GDN planes");
      Settle(hip::CopySnapshotToDevice(cv.gdn_history[l],
                                       s.private_blob.data() + off,
                                       history_row_bytes_, nullptr),
             "history restore");
      off += history_row_bytes_;
      Settle(hip::CopySnapshotToDevice(cv.gdn_state[l],
                                       s.private_blob.data() + off,
                                       state_row_bytes_, nullptr),
             "state restore");
      off += state_row_bytes_;
    }
    if (has_mtp_) {
      if (cv.mtp_prev_hidden == nullptr)
        throw std::logic_error("qwen36 slot lost its draft hidden plane");
      Settle(hip::CopySnapshotToDevice(cv.mtp_prev_hidden,
                                       s.private_blob.data() + off,
                                       hidden_bytes_, nullptr),
             "draft hidden restore");
      off += hidden_bytes_;
    }
    s.session().RefreshF16Mirrors(s.target, s.mtp_target);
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

bool Qwen36A3BCacheAdapter::Invalidate(cache::Slot& slot) noexcept {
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

}  // namespace gufo::models::qwen36_a3b
