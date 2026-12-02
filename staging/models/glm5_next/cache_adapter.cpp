#include "staging/models/glm5_next/cache_adapter.hpp"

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

namespace gufo::models::glm5_next {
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
        std::string("glm5 state copy: ") + what + ": " +
        hipGetErrorString(submitted != hipSuccess ? submitted : settled));
}

constexpr std::uint32_t kLayoutVersion = 1;
// Header: version, position, logits_valid, vocab. The draft write cursor
// rewinds with the trunk position (RollbackVerify keeps them aligned), so a
// single position describes every row cache.
constexpr std::size_t kPrivateHeaderBytes = 16;
constexpr Rows kRowsPerChunk = 256;

}  // namespace

// ---- slot -------------------------------------------------------------------

class Glm5NextCacheAdapter::Glm5CacheSlot final : public cache::Slot {
public:
  friend class Glm5NextCacheAdapter;

  Glm5CacheSlot(Glm5NextCacheAdapter& adapter, cache::MutationGuard& guard,
                std::shared_ptr<Session> session)
      : adapter_(adapter), guard_(guard), session_(std::move(session)) {}

  ~Glm5CacheSlot() override { ReleaseAll(); }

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
  Glm5NextCacheAdapter& adapter_;
  cache::MutationGuard& guard_;
  std::shared_ptr<Session> session_;
};

// ---- adapter ----------------------------------------------------------------

Glm5NextCacheAdapter::Glm5NextCacheAdapter(std::shared_ptr<Model> model,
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
    throw std::invalid_argument("glm5 cache adapter needs a model");
  if (identity_.empty())
    throw std::invalid_argument("glm5 cache identity must not be empty");
  const Config& c = model_->config();
  if (c.num_layers == 0 || model_->VocabSize() == 0)
    throw std::invalid_argument("glm5 model has an unusable configuration");
  vocab_ = model_->VocabSize();
  has_mtp_ = model_->HasMtp();

  latent_row_bytes_ = static_cast<std::size_t>(c.kv_lora_rank) * 2u;
  pool_row_bytes_ = static_cast<std::size_t>(c.indexer_key_len) * 2u * 4u;
  // The conv ring holds (kernel-1) taps over the convolved q/k/v streams of
  // the inner width, and the recurrent state one [head, d, d] matrix per KDA
  // layer; both are fixed size, so the private blob records them per layer
  // between the header and the logits, with the draft seed hidden vector in
  // front of the logits when the session runs the nextn block.
  conv_row_bytes_ = static_cast<std::size_t>(c.ssm_conv_kernel - 1u) * 3u *
                    c.KdaInnerSize() * 4u;
  state_row_bytes_ = static_cast<std::size_t>(c.kda_heads) * c.kda_head_dim *
                     c.kda_head_dim * 4u;
  hidden_bytes_ = (has_mtp_ && use_mtp_)
                      ? static_cast<std::size_t>(c.hidden_size) * 4u
                      : 0u;
  if (latent_row_bytes_ == 0 || pool_row_bytes_ == 0)
    throw std::invalid_argument("glm5 DSA layers have a zero row");
  kda_bytes_ = 0;
  for (std::uint32_t l = 0; l < c.num_layers; ++l) {
    if (c.IsDsaLayer(l))
      continue;
    if (conv_row_bytes_ == 0 || state_row_bytes_ == 0)
      throw std::invalid_argument("glm5 KDA layers have a zero state width");
    kda_bytes_ += conv_row_bytes_ + state_row_bytes_;
  }
  private_bytes_ = kPrivateHeaderBytes + kda_bytes_ + hidden_bytes_ +
                   static_cast<std::size_t>(vocab_) * 4u;

  // Row components: latent then pool per DSA layer (ascending), then the
  // draft block's pair - only when MTP decoding fills them, since a plain
  // session never writes the draft caches and a frontier must not claim
  // rows that decoding another mode produced. The private component is
  // last, so its id indexes descriptors_.size() - 1.
  descriptors_.reserve(2ull * c.num_layers + 3ull);
  std::size_t dsa_slot = 0;
  for (std::uint32_t l = 0; l < c.num_layers; ++l) {
    if (!c.IsDsaLayer(l))
      continue;
    for (std::uint32_t part = 0; part < 2u; ++part) {
      row_planes_.push_back(part == 0u ? RowPlane::kLatent : RowPlane::kPool);
      row_slots_.push_back(dsa_slot);
      row_bytes_.push_back(part == 0u ? latent_row_bytes_ : pool_row_bytes_);
      cache::ComponentDescriptor d;
      d.id = cache::ComponentId{
          static_cast<std::uint32_t>(descriptors_.size()) + 1u};
      d.layout_version = kLayoutVersion;
      d.kind = cache::ComponentKind::kAppendRows;
      d.row_bytes = row_bytes_.back();
      d.rows_per_chunk = kRowsPerChunk;
      descriptors_.push_back(d);
    }
    ++dsa_slot;
  }
  if (has_mtp_ && use_mtp_) {
    for (const RowPlane plane :
         {RowPlane::kDraftLatent, RowPlane::kDraftPool}) {
      const std::size_t rb =
          plane == RowPlane::kDraftLatent ? latent_row_bytes_ : pool_row_bytes_;
      row_planes_.push_back(plane);
      row_slots_.push_back(0);  // unused for the draft pair
      row_bytes_.push_back(rb);
      cache::ComponentDescriptor d;
      d.id = cache::ComponentId{
          static_cast<std::uint32_t>(descriptors_.size()) + 1u};
      d.layout_version = kLayoutVersion;
      d.kind = cache::ComponentKind::kAppendRows;
      d.row_bytes = rb;
      d.rows_per_chunk = kRowsPerChunk;
      descriptors_.push_back(d);
    }
  }
  if (row_planes_.empty())
    throw std::invalid_argument("glm5 model has no DSA layers");
  private_id_ =
      cache::ComponentId{static_cast<std::uint32_t>(descriptors_.size()) + 1u};
  cache::ComponentDescriptor p;
  p.id = private_id_;
  p.layout_version = kLayoutVersion;
  p.kind = cache::ComponentKind::kPrivateState;
  p.state_bytes = private_bytes_;
  descriptors_.push_back(p);
}

Glm5NextCacheAdapter::Glm5CacheSlot& Glm5NextCacheAdapter::AsSlot(
    cache::Slot& slot) const {
  auto* s = dynamic_cast<Glm5CacheSlot*>(&slot);
  if (s == nullptr || &s->adapter_ != this)
    throw std::invalid_argument("slot belongs to another GLM-5 cache adapter");
  return *s;
}

const cache::ComponentDescriptor& Glm5NextCacheAdapter::Descriptor(
    cache::ComponentId id) const {
  if (id.value == 0 || id.value > descriptors_.size())
    throw std::invalid_argument("invalid glm5 component id");
  return descriptors_[id.value - 1];
}

std::size_t Glm5NextCacheAdapter::RowComponent(cache::ComponentId id) const {
  const auto& d = Descriptor(id);
  if (!cache::HasRows(d.kind))
    throw std::invalid_argument("component is not a glm5 row stream");
  return id.value - 1;
}

void Glm5NextCacheAdapter::CheckKdaSizes(const SessionCacheViews& views) const {
  const std::size_t kda_count =
      conv_row_bytes_ + state_row_bytes_ == 0
          ? 0
          : kda_bytes_ / (conv_row_bytes_ + state_row_bytes_);
  if (views.conv.size() != kda_count || views.kda.size() != kda_count ||
      views.conv_bytes != conv_row_bytes_ ||
      views.state_bytes != state_row_bytes_)
    throw std::logic_error(
        "glm5 session caches do not match the geometry "
        "the cache components were built with");
}

std::vector<Glm5NextCacheAdapter::PrivateSegment>
Glm5NextCacheAdapter::PrivateSegments(const Session& session) const {
  const Config& c = model_->config();
  const auto views = session.CacheViews();
  CheckKdaSizes(views);
  const auto logits = session.Logits();
  std::vector<PrivateSegment> segs;
  segs.reserve(c.num_layers + 3ull);
  // The header lives in a caller-side buffer; segments beyond it reference
  // either a KDA plane, the draft seed hidden row, or the session's logit
  // row. A frontier without logits (a zero-row restore) reads them as zero
  // through a null host pointer.
  std::size_t off = kPrivateHeaderBytes;
  std::size_t kda_slot = 0;
  for (std::uint32_t l = 0; l < c.num_layers; ++l) {
    if (c.IsDsaLayer(l))
      continue;
    segs.push_back({off, off + conv_row_bytes_, nullptr, views.conv[kda_slot]});
    off += conv_row_bytes_;
    segs.push_back({off, off + state_row_bytes_, nullptr, views.kda[kda_slot]});
    off += state_row_bytes_;
    ++kda_slot;
  }
  if (hidden_bytes_ != 0) {
    segs.push_back({off, off + hidden_bytes_, nullptr, views.draft_hidden});
    off += hidden_bytes_;
  }
  segs.push_back(
      {off, off + static_cast<std::size_t>(vocab_) * 4u,
       logits.empty() ? nullptr : static_cast<const void*>(logits.data()),
       nullptr});
  return segs;
}

void Glm5NextCacheAdapter::SerializeFrontier(const Session& session,
                                             std::span<std::byte> out,
                                             std::size_t offset) const {
  if (offset > private_bytes_ || out.size() > private_bytes_ - offset)
    throw std::invalid_argument("invalid glm5 private capture range");
  if (out.empty())
    return;
  const std::uint32_t position = session.Position();
  // An empty frontier carries no logits: the reader treats it as "feed the
  // prompt next" instead of sampling stale scratch.
  const std::uint32_t logits_valid = position == 0U ? 0U : 1U;
  std::byte header[kPrivateHeaderBytes];
  std::memcpy(header + 0, &kLayoutVersion, 4);
  std::memcpy(header + 4, &position, 4);
  std::memcpy(header + 8, &logits_valid, 4);
  std::memcpy(header + 12, &vocab_, 4);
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

std::vector<cache::BackingClass> Glm5NextCacheAdapter::BackingPlan(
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

cache::Capabilities Glm5NextCacheAdapter::GetCapabilities() const {
  return {/*continuation=*/true, /*persistent_encoding=*/false,
          /*shared_restore=*/false};
}

std::span<const cache::ComponentDescriptor> Glm5NextCacheAdapter::Components()
    const {
  return descriptors_;
}

cache::Identity Glm5NextCacheAdapter::CompatibilityIdentity() const {
  return identity_;
}

std::unique_ptr<cache::Slot> Glm5NextCacheAdapter::CreateSlot(
    cache::MutationGuard& guard) {
  std::string error;
  auto session = model_->CreateSession(max_context_, &error);
  if (session == nullptr)
    throw std::runtime_error("Failed to create glm5 cache session: " + error);
  // Draft speculation is a per-session decode property, and the draft row
  // components exist exactly for the mode that fills them (folded into the
  // compatibility identity), so restoring into another mode can never mix
  // half-written draft caches with the trunk.
  session->SetMtpEnabled(use_mtp_);
  session->SetDraftLimits(min_drafts_, max_drafts_);
  return std::make_unique<Glm5CacheSlot>(*this, guard, std::move(session));
}

Session& Glm5NextCacheAdapter::GetSession(cache::Slot& slot) {
  auto& s = AsSlot(slot);
  if (!s.IsValid())
    throw std::logic_error("glm5 slot is not ready for execution");
  return s.session();
}

std::vector<cache::ComponentPosition> Glm5NextCacheAdapter::Positions(
    const cache::Slot& slot) const {
  auto& s = AsSlot(const_cast<cache::Slot&>(slot));
  if (s.failed)
    throw std::logic_error("cannot query a failed glm5 slot");
  if (s.restoring)
    return s.expected;
  // Every row cache counts one shared cursor: RollbackVerify rewinds the
  // draft write cursor together with the trunk position, and the private
  // component is keyed by the same committed position.
  const Rows position = static_cast<Rows>(s.session().Position());
  std::vector<cache::ComponentPosition> p;
  p.reserve(descriptors_.size());
  for (const auto& d : descriptors_)
    p.push_back({d.id, position});
  return p;
}

std::vector<Rows> Glm5NextCacheAdapter::PlanPrefill(const cache::Slot&,
                                                    Rows first,
                                                    Rows end) const {
  if (first > end || end > max_context_)
    throw std::invalid_argument("invalid glm5 prefill plan");
  const Rows chunk = std::max<Rows>(1, model_->PrefillChunk());
  std::vector<Rows> plan;
  while (first < end) {
    first += std::min<Rows>(end - first, chunk);
    plan.push_back(first);
  }
  return plan;
}

// ---- capture ----------------------------------------------------------------

void* Glm5NextCacheAdapter::RowPlaneBase(const SessionCacheViews& cv, int plane,
                                         std::size_t slot) {
  switch (static_cast<RowPlane>(plane)) {
    case RowPlane::kLatent:
      return slot < cv.latent.size() ? cv.latent[slot] : nullptr;
    case RowPlane::kPool:
      return slot < cv.pool.size() ? cv.pool[slot] : nullptr;
    case RowPlane::kDraftLatent:
      return cv.latent.empty() ? nullptr : cv.latent.back();
    case RowPlane::kDraftPool:
      return cv.pool.empty() ? nullptr : cv.pool.back();
  }
  return nullptr;
}

cache::Completion Glm5NextCacheAdapter::CapturePrivate(
    const cache::Slot& slot, cache::ComponentId id, std::span<std::byte> bytes,
    cache::Stream&) {
  const auto& d = Descriptor(id);
  if (d.kind != cache::ComponentKind::kPrivateState ||
      bytes.size() != private_bytes_)
    throw std::invalid_argument("incorrect glm5 private buffer");
  auto& s = AsSlot(const_cast<cache::Slot&>(slot));
  if (!s.IsValid())
    throw std::logic_error("cannot read an invalid glm5 slot");
  Settle(hipSuccess, "before private capture");  // settle pending forwards
  SerializeFrontier(s.session(), bytes, 0);
  return Done();
}

cache::Completion Glm5NextCacheAdapter::CapturePrivatePiece(
    const cache::Slot& slot, cache::ComponentId id, std::size_t offset,
    std::span<std::byte> bytes, cache::Stream&) {
  const auto& d = Descriptor(id);
  if (d.kind != cache::ComponentKind::kPrivateState)
    throw std::invalid_argument("component is not private state");
  auto& s = AsSlot(const_cast<cache::Slot&>(slot));
  if (!s.IsValid())
    throw std::logic_error("cannot read an invalid glm5 slot");
  Settle(hipSuccess, "before private capture");
  SerializeFrontier(s.session(), bytes, offset);
  return Done();
}

cache::Completion Glm5NextCacheAdapter::CopyRowsOut(const cache::Slot& slot,
                                                    cache::ComponentId id,
                                                    Rows first, Rows end,
                                                    std::span<std::byte> bytes,
                                                    cache::Stream&) {
  auto& s = AsSlot(const_cast<cache::Slot&>(slot));
  if (!s.IsValid())
    throw std::logic_error("cannot read an invalid glm5 slot");
  const std::size_t idx = RowComponent(id);
  const std::size_t rb = row_bytes_[idx];
  const Rows position = static_cast<Rows>(s.session().Position());
  if (first > end || end > position || bytes.size() != (end - first) * rb)
    throw std::invalid_argument("invalid glm5 row capture");
  if (first == end)
    return Done();
  Settle(hipSuccess, "before row capture");
  const auto cv = s.session().CacheViews();
  void* plane =
      RowPlaneBase(cv, static_cast<int>(row_planes_[idx]), row_slots_[idx]);
  if (plane == nullptr)
    throw std::invalid_argument("invalid glm5 row capture");
  void* dev =
      static_cast<std::byte*>(plane) + static_cast<std::size_t>(first) * rb;
  Settle(hip::CopySnapshotToHost(bytes.data(), dev, bytes.size(), nullptr),
         "row capture");
  return Done();
}

// ---- restore ----------------------------------------------------------------

void Glm5NextCacheAdapter::BeginRestore(
    cache::Slot& slot, std::span<const cache::ComponentPosition> positions) {
  auto& s = AsSlot(slot);
  if (s.restoring || s.failed)
    throw std::logic_error("glm5 slot is not ready for a restore");
  if (positions.size() != descriptors_.size())
    throw std::invalid_argument("incomplete glm5 restore positions");
  std::vector<cache::ComponentPosition> expected;
  expected.reserve(descriptors_.size());
  for (const auto& d : descriptors_) {
    if (std::ranges::count(positions, d.id, &cache::ComponentPosition::id) != 1)
      throw std::invalid_argument("missing or duplicate glm5 frontier");
    expected.push_back(
        *std::ranges::find(positions, d.id, &cache::ComponentPosition::id));
  }
  const Rows target = expected.back().valid_rows;  // private component
  if (target > max_context_)
    throw std::invalid_argument("glm5 frontier exceeds the context");
  for (std::size_t i = 0; i + 1 < expected.size(); ++i) {
    if (expected[i].id != descriptors_[i].id)
      throw std::invalid_argument("inconsistent glm5 component frontiers");
    if (cache::HasRows(descriptors_[i].kind) &&
        expected[i].valid_rows != target)
      throw std::invalid_argument("inconsistent glm5 component frontiers");
  }
  // Guard every range that will be replaced while the previous state is still
  // readable, then disable execution by adopting the head with no logits.
  s.GuardAll();
  Settle(hipSuccess, "before restore");
  s.session().AdoptRestoredFrontier(static_cast<std::uint32_t>(target), nullptr,
                                    0);
  s.expected = std::move(expected);
  s.coverage.assign(descriptors_.size(), {});
  s.private_blob.assign(private_bytes_, std::byte{0});
  s.target = target;
  s.restoring = true;
}

cache::Completion Glm5NextCacheAdapter::CopyRowsIn(
    cache::Slot& slot, cache::ComponentId id, Rows first, Rows end,
    std::span<const std::byte> bytes, cache::Stream&) {
  auto& s = AsSlot(slot);
  if (!s.restoring || s.failed)
    throw std::logic_error("glm5 load requires an unfailed restore");
  try {
    const std::size_t idx = RowComponent(id);
    const std::size_t rb = row_bytes_[idx];
    const Rows valid = s.expected[id.value - 1].valid_rows;
    if (first > end || end > valid || bytes.size() != (end - first) * rb) {
      s.failed = true;
      throw std::invalid_argument("invalid glm5 row restore");
    }
    if (first < end) {
      const auto cv = s.session().CacheViews();
      void* plane =
          RowPlaneBase(cv, static_cast<int>(row_planes_[idx]), row_slots_[idx]);
      if (plane == nullptr) {
        s.failed = true;
        throw std::invalid_argument("invalid glm5 row restore");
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

cache::Completion Glm5NextCacheAdapter::LoadPrivate(
    cache::Slot& slot, cache::ComponentId id, std::span<const std::byte> bytes,
    cache::Stream& stream) {
  auto& s = AsSlot(slot);
  if (!s.restoring || s.failed)
    throw std::logic_error("glm5 load requires an unfailed restore");
  if (Descriptor(id).kind != cache::ComponentKind::kPrivateState ||
      bytes.size() != private_bytes_) {
    s.failed = true;
    throw std::invalid_argument("incorrect glm5 private buffer size");
  }
  return LoadPrivatePiece(slot, id, 0, bytes, stream);
}

cache::Completion Glm5NextCacheAdapter::LoadPrivatePiece(
    cache::Slot& slot, cache::ComponentId id, std::size_t offset,
    std::span<const std::byte> bytes, cache::Stream&) {
  auto& s = AsSlot(slot);
  if (!s.restoring || s.failed)
    throw std::logic_error("glm5 load requires an unfailed restore");
  try {
    if (Descriptor(id).kind != cache::ComponentKind::kPrivateState ||
        offset > private_bytes_ || bytes.size() > private_bytes_ - offset) {
      s.failed = true;
      throw std::invalid_argument("invalid glm5 private piece");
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

bool Glm5NextCacheAdapter::Validate(
    cache::Slot& slot, std::span<const cache::ComponentPosition> positions) {
  auto& s = AsSlot(slot);
  if (!s.restoring)
    throw std::logic_error("glm5 validation requires an active restore");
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
      // The blob carries the KDA conv rings and states, so every byte must
      // be present.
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
      vocab != vocab_ || (logits_valid == 0u) != (target == 0u))
    return refuse();
  // Install the fixed-size KDA planes and the draft seed hidden from the
  // blob, then publish the head. The latent/pool rows are the cache itself
  // (no derived mirrors to refresh). Every byte they need arrived with the
  // private component, so a mid-copy failure only latches the slot as
  // failed; the runner falls back to a full prefill.
  try {
    Settle(hipSuccess, "before frontier install");
    const auto cv = s.session().CacheViews();
    CheckKdaSizes(cv);
    const Config& c = model_->config();
    std::size_t off = kPrivateHeaderBytes;
    std::size_t kda_slot = 0;
    for (std::uint32_t l = 0; l < c.num_layers; ++l) {
      if (c.IsDsaLayer(l))
        continue;
      if (cv.conv[kda_slot] == nullptr || cv.kda[kda_slot] == nullptr)
        throw std::logic_error("glm5 slot lost its KDA planes");
      Settle(hip::CopySnapshotToDevice(cv.conv[kda_slot],
                                       s.private_blob.data() + off,
                                       conv_row_bytes_, nullptr),
             "conv ring restore");
      off += conv_row_bytes_;
      Settle(hip::CopySnapshotToDevice(cv.kda[kda_slot],
                                       s.private_blob.data() + off,
                                       state_row_bytes_, nullptr),
             "state restore");
      off += state_row_bytes_;
      ++kda_slot;
    }
    if (hidden_bytes_ != 0) {
      if (cv.draft_hidden == nullptr)
        throw std::logic_error("glm5 slot lost its draft seed row");
      Settle(hip::CopySnapshotToDevice(cv.draft_hidden,
                                       s.private_blob.data() + off,
                                       hidden_bytes_, nullptr),
             "draft hidden restore");
      off += hidden_bytes_;
    }
    const float* logits =
        logits_valid != 0u
            ? reinterpret_cast<const float*>(s.private_blob.data() + off)
            : nullptr;
    s.session().AdoptRestoredFrontier(target, logits,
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
  return true;
}

bool Glm5NextCacheAdapter::Invalidate(cache::Slot& slot) noexcept {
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

}  // namespace gufo::models::glm5_next
