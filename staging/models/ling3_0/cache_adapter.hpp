#ifndef GUFO_MODELS_LING3_FLASH_CACHE_ADAPTER_HPP_
#define GUFO_MODELS_LING3_FLASH_CACHE_ADAPTER_HPP_

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

#include "src/runtime/cache/adapter.hpp"
#include "src/runtime/cache/identity.hpp"
#include "src/runtime/cache/types.hpp"
#include "staging/models/ling3_0/engine.hpp"

namespace gufo::models::ling3_0 {

/// Each engine session owns position-major MLA rows ([context][kv_lora_rank]
/// plus [context][rotary_dim], F32) for every attention layer, and - when the
/// artifact ships one - a separate draft MLP's MTP row caches of the same
/// widths, whose valid rows trail the trunk head (a plain session leaves them
/// empty entirely). The KDA linear layers carry a fixed-size conv history plus
/// one recurrent state per layer; those hold the model's entire history and
/// cannot be rewound, so they travel in the private-state component together
/// with the frontier metadata and the last-token logits, which makes one
/// capture cover every byte a continuation needs. KDA planes are not row
/// streams; a restored frontier therefore pins the conv/state bytes beside
/// the trunk and draft positions in its header.
class Ling3CacheAdapter final : public cache::Adapter {
public:
  Ling3CacheAdapter(std::shared_ptr<Model> model, std::uint32_t max_context,
                    cache::Identity identity, bool use_mtp,
                    std::uint32_t min_drafts, std::uint32_t max_drafts);

  /// The public session a bound slot drives. Throws if the slot is not ready
  /// (mid-restore, failed, or foreign).
  [[nodiscard]] Session& GetSession(cache::Slot&);

  [[nodiscard]] std::vector<cache::BackingClass> BackingPlan(
      std::size_t ram_bytes) const override;
  [[nodiscard]] cache::Capabilities GetCapabilities() const override;
  [[nodiscard]] std::span<const cache::ComponentDescriptor> Components()
      const override;
  [[nodiscard]] cache::Identity CompatibilityIdentity() const override;
  [[nodiscard]] std::unique_ptr<cache::Slot> CreateSlot(
      cache::MutationGuard&) override;
  [[nodiscard]] std::vector<cache::ComponentPosition> Positions(
      const cache::Slot&) const override;
  [[nodiscard]] std::vector<cache::Rows> PlanPrefill(
      const cache::Slot&, cache::Rows first, cache::Rows end) const override;

  void BeginRestore(cache::Slot&,
                    std::span<const cache::ComponentPosition>) override;
  [[nodiscard]] cache::Completion CapturePrivate(const cache::Slot&,
                                                 cache::ComponentId,
                                                 std::span<std::byte>,
                                                 cache::Stream&) override;
  [[nodiscard]] cache::Completion CapturePrivatePiece(const cache::Slot&,
                                                      cache::ComponentId,
                                                      std::size_t,
                                                      std::span<std::byte>,
                                                      cache::Stream&) override;
  [[nodiscard]] cache::Completion LoadPrivate(cache::Slot&, cache::ComponentId,
                                              std::span<const std::byte>,
                                              cache::Stream&) override;
  [[nodiscard]] cache::Completion LoadPrivatePiece(cache::Slot&,
                                                   cache::ComponentId,
                                                   std::size_t,
                                                   std::span<const std::byte>,
                                                   cache::Stream&) override;
  [[nodiscard]] cache::Completion CopyRowsOut(
      const cache::Slot&, cache::ComponentId, cache::Rows first,
      cache::Rows end, std::span<std::byte>, cache::Stream&) override;
  [[nodiscard]] cache::Completion CopyRowsIn(cache::Slot&, cache::ComponentId,
                                             cache::Rows first, cache::Rows end,
                                             std::span<const std::byte>,
                                             cache::Stream&) override;
  [[nodiscard]] bool Validate(
      cache::Slot&, std::span<const cache::ComponentPosition>) override;
  [[nodiscard]] bool Invalidate(cache::Slot&) noexcept override;

private:
  class Ling3CacheSlot;

  [[nodiscard]] Ling3CacheSlot& AsSlot(cache::Slot&) const;
  // Maps a row component id onto its index into row_planes_/row_bytes_/
  // coverage; throws on a private id or a component from another adapter.
  [[nodiscard]] std::size_t RowComponent(cache::ComponentId) const;
  [[nodiscard]] const cache::ComponentDescriptor& Descriptor(
      cache::ComponentId) const;
  // Serializes the requested slice [offset, offset + out.size()) of the
  // private blob (header, per-KDA-layer conv and state planes, logits) of a
  // live session. KDA bytes come straight from the device planes.
  void SerializeFrontier(const Session&, std::span<std::byte> out,
                         std::size_t offset) const;

  // One private-blob source segment covering header bytes [start, end):
  // exactly one source pointer is set - `host` for header/logit bytes,
  // `device` for a KDA plane - and both null means the bytes read as zero.
  struct PrivateSegment {
    std::size_t start;
    std::size_t end;
    const void* host;
    void* device;
  };
  [[nodiscard]] std::vector<PrivateSegment> PrivateSegments(
      const Session&) const;
  // Resolves a row component's live device plane (null when absent).
  [[nodiscard]] static void* RowPlaneBase(const Session::SessionCacheViews&,
                                          int plane, std::size_t layer);
  // True for the components whose valid rows are the draft position.
  [[nodiscard]] static bool IsDraftComponent(int plane);

  enum class RowPlane : std::uint8_t { kMlaKv, kMlaKpe, kMtpKv, kMtpKpe };

  std::shared_ptr<Model> model_;
  std::uint32_t max_context_;
  std::uint32_t vocab_;
  std::size_t kda_bytes_;      ///< conv+state bytes over all KDA layers
  std::size_t private_bytes_;  ///< header + kda_bytes_ + logits
  std::size_t layer_count_;
  bool use_mtp_;
  std::uint32_t min_drafts_;
  std::uint32_t max_drafts_;
  std::vector<RowPlane> row_planes_;
  std::vector<std::size_t> row_layers_;
  std::vector<std::size_t> row_bytes_;
  cache::ComponentId private_id_;
  cache::Identity identity_;
  std::vector<cache::ComponentDescriptor> descriptors_;
};

}  // namespace gufo::models::ling3_0

#endif  // GUFO_MODELS_LING3_FLASH_CACHE_ADAPTER_HPP_
