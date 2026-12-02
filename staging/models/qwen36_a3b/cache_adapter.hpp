#ifndef GUFO_MODELS_QWEN36_A3B_CACHE_ADAPTER_HPP_
#define GUFO_MODELS_QWEN36_A3B_CACHE_ADAPTER_HPP_

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

#include "src/runtime/cache/adapter.hpp"
#include "src/runtime/cache/identity.hpp"
#include "src/runtime/cache/types.hpp"
#include "staging/models/qwen36_a3b/engine.hpp"

namespace gufo::models::qwen36_a3b {

/// Each engine session owns position-major K and V rows ([context]
/// [num_kv_heads][head_dim], F32) for every full-attention layer, and - when
/// the artifact ships one - a separate MTP draft cache pair of the same
/// widths, whose valid rows trail the trunk head (a plain session leaves them
/// empty entirely). The Gated DeltaNet layers carry a fixed-size conv history
/// plus one recurrent state per layer; those hold the model's entire history
/// and cannot be rewound, so they travel in the private-state component
/// together with the frontier metadata, the draft hidden vector and the
/// last-token logits, which makes one capture cover every byte a continuation
/// needs. GDN planes are not row streams; a restored frontier therefore pins
/// the history/state bytes beside the trunk and draft positions in its
/// header. The FP16 KV mirrors the forward path maintains are derived data
/// and are regenerated from the restored FP32 rows, never captured.
class Qwen36A3BCacheAdapter final : public cache::Adapter {
public:
  Qwen36A3BCacheAdapter(std::shared_ptr<Model> model, std::uint32_t max_context,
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
  class Qwen36CacheSlot;

  [[nodiscard]] Qwen36CacheSlot& AsSlot(cache::Slot&) const;
  // Maps a row component id onto its index into row_planes_/row_layers_/
  // row_bytes_/coverage; throws on a private id or a component from another
  // adapter.
  [[nodiscard]] std::size_t RowComponent(cache::ComponentId) const;
  [[nodiscard]] const cache::ComponentDescriptor& Descriptor(
      cache::ComponentId) const;
  // Serializes the requested slice [offset, offset + out.size()) of the
  // private blob (header, per-GDN-layer history and state planes, draft
  // hidden, logits) of a live session. GDN and draft-hidden bytes come
  // straight from the device planes.
  void SerializeFrontier(const Session&, std::span<std::byte> out,
                         std::size_t offset) const;

  // One private-blob source segment covering header bytes [start, end):
  // exactly one source pointer is set - `host` for header/logit bytes,
  // `device` for a GDN or draft-hidden plane - and both null means the bytes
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
  [[nodiscard]] static void* RowPlaneBase(const Session::SessionCacheViews&,
                                          int plane, std::size_t layer);
  // True for the components whose valid rows are the draft position.
  [[nodiscard]] static bool IsDraftComponent(int plane);

  enum class RowPlane : std::uint8_t { kTrunkK, kTrunkV, kMtpK, kMtpV };

  std::shared_ptr<Model> model_;
  std::uint32_t max_context_;
  std::uint32_t vocab_;
  std::size_t kv_row_bytes_;       ///< num_kv_heads * head_dim * sizeof(float)
  std::size_t history_row_bytes_;  ///< one GDN layer's conv history
  std::size_t state_row_bytes_;    ///< one GDN layer's recurrent state
  std::size_t hidden_bytes_;       ///< one draft hidden row, 0 without MTP
  std::size_t gdn_bytes_;          ///< history+state bytes over all GDN layers
  std::size_t private_bytes_;      ///< header + gdn_bytes_ + hidden + logits
  bool has_mtp_;
  bool use_mtp_;
  std::uint32_t min_drafts_;
  std::uint32_t max_drafts_;
  std::vector<RowPlane> row_planes_;
  std::vector<std::size_t> row_layers_;  ///< layer index; 0 for draft planes
  std::vector<std::size_t> row_bytes_;
  cache::ComponentId private_id_;
  cache::Identity identity_;
  std::vector<cache::ComponentDescriptor> descriptors_;
};

}  // namespace gufo::models::qwen36_a3b

#endif  // GUFO_MODELS_QWEN36_A3B_CACHE_ADAPTER_HPP_
