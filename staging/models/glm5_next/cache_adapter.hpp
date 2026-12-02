#ifndef GUFO_MODELS_GLM5_NEXT_CACHE_ADAPTER_HPP_
#define GUFO_MODELS_GLM5_NEXT_CACHE_ADAPTER_HPP_

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

#include "src/runtime/cache/adapter.hpp"
#include "src/runtime/cache/identity.hpp"
#include "src/runtime/cache/types.hpp"
#include "staging/models/glm5_next/engine.hpp"

namespace gufo::models::glm5_next {

/// Each engine session owns per-token MLA latent rows ([context]
/// [kv_lora_rank], binary16) and indexer pool rows ([context]
/// [2 * indexer_key_len], F32) for every DSA layer, and - when the artifact
/// ships one - the nextn draft block's pair of the same widths, written only
/// while MTP decoding is enabled, so its components exist exactly when the
/// session that fills them does. The KDA layers carry a fixed-size conv ring
/// plus one recurrent state per layer; those hold the model's entire history
/// and cannot be rewound, so they travel in the private-state component
/// together with the frontier metadata, the draft seed hidden vector and the
/// last-token logits, which makes one capture cover every byte a
/// continuation needs. Every row cache counts positions the same way (the
/// draft cursor trails a completed draft round), so a restore installs one
/// uniform row position plus the private bytes and pins nothing else.
class Glm5NextCacheAdapter final : public cache::Adapter {
public:
  Glm5NextCacheAdapter(std::shared_ptr<Model> model, std::uint32_t max_context,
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
  class Glm5CacheSlot;

  [[nodiscard]] Glm5CacheSlot& AsSlot(cache::Slot&) const;
  // Maps a row component id onto its index into row_planes_/row_slots_/
  // row_bytes_/coverage; throws on a private id or a component from another
  // adapter.
  [[nodiscard]] std::size_t RowComponent(cache::ComponentId) const;
  [[nodiscard]] const cache::ComponentDescriptor& Descriptor(
      cache::ComponentId) const;
  // Serializes the requested slice [offset, offset + out.size()) of the
  // private blob (header, per-KDA-layer conv ring and state planes, draft
  // seed hidden, logits) of a live session. KDA and draft-hidden bytes come
  // straight from the device planes.
  void SerializeFrontier(const Session&, std::span<std::byte> out,
                         std::size_t offset) const;

  // One private-blob source segment covering header bytes [start, end):
  // exactly one source pointer is set - `host` for header/logit bytes,
  // `device` for a KDA or draft-hidden plane - and both null means the bytes
  // read as zero.
  struct PrivateSegment {
    std::size_t start;
    std::size_t end;
    const void* host;
    void* device;
  };
  [[nodiscard]] std::vector<PrivateSegment> PrivateSegments(
      const Session&) const;
  // Resolves a row component's live device plane (null when absent).
  [[nodiscard]] static void* RowPlaneBase(const SessionCacheViews&, int plane,
                                          std::size_t slot);
  // Throws unless the session's KDA plane sizes match the blob geometry the
  // descriptors were built with.
  void CheckKdaSizes(const SessionCacheViews&) const;

  enum class RowPlane : std::uint8_t {
    kLatent,
    kPool,
    kDraftLatent,
    kDraftPool
  };

  std::shared_ptr<Model> model_;
  std::uint32_t max_context_;
  std::uint32_t vocab_;
  std::size_t latent_row_bytes_;  ///< kv_lora_rank * sizeof(binary16)
  std::size_t pool_row_bytes_;    ///< 2 * indexer_key_len * sizeof(float)
  std::size_t conv_row_bytes_;    ///< one KDA layer's conv ring
  std::size_t state_row_bytes_;   ///< one KDA layer's recurrent state
  std::size_t hidden_bytes_;      ///< one seed hidden row, 0 without drafts
  std::size_t kda_bytes_;         ///< ring+state bytes over all KDA layers
  std::size_t private_bytes_;     ///< header + kda_bytes_ + hidden + logits
  bool has_mtp_;
  bool use_mtp_;
  std::uint32_t min_drafts_;
  std::uint32_t max_drafts_;
  std::vector<RowPlane> row_planes_;
  std::vector<std::size_t> row_slots_;  ///< index into the views' plane list
  std::vector<std::size_t> row_bytes_;
  cache::ComponentId private_id_;
  cache::Identity identity_;
  std::vector<cache::ComponentDescriptor> descriptors_;
};

}  // namespace gufo::models::glm5_next

#endif  // GUFO_MODELS_GLM5_NEXT_CACHE_ADAPTER_HPP_
