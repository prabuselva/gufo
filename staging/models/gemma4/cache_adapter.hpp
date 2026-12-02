#ifndef GUFO_MODELS_GEMMA4_CACHE_ADAPTER_HPP_
#define GUFO_MODELS_GEMMA4_CACHE_ADAPTER_HPP_

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

#include "src/runtime/cache/adapter.hpp"
#include "src/runtime/cache/identity.hpp"
#include "src/runtime/cache/types.hpp"
#include "staging/models/gemma4/engine.hpp"

namespace gufo::models::gemma4 {

/// Each engine session owns its own per-layer K/V caches (position-major
/// `[context][NumKvHeads*HeadDim]`, F16); the MTP draft has no cache of its own
/// because the artifact shares the trunk KV for every one of its layers. So the
/// component cache stores exactly the trunk rows - K then V per layer, one
/// component per live device plane - plus one private-state component carrying
/// the frontier metadata and the last-token logits. Rows are plain absolute
/// rows (kAppendRows); the sliding-window layers simply retain more rows than a
/// continuation re-reads. Row width varies between the SWA and full-attention
/// layers, so each row component records its own `row_bytes`.
class Gemma4CacheAdapter final : public cache::Adapter {
public:
  Gemma4CacheAdapter(std::shared_ptr<Model> model, std::uint32_t max_context,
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
  class Gemma4CacheSlot;

  [[nodiscard]] Gemma4CacheSlot& AsSlot(cache::Slot&) const;
  // Maps a row component id onto its index into row_bytes_/coverage; throws on
  // a private id or a component from another adapter. A component index of
  // `idx` is layer `idx / 2`, K when `idx % 2 == 0` else V.
  [[nodiscard]] std::size_t RowComponent(cache::ComponentId) const;
  [[nodiscard]] const cache::ComponentDescriptor& Descriptor(
      cache::ComponentId) const;
  // Serializes the private frontier (header + logits) of a live session into
  // `out` (private_bytes_ long); only the requested slice is copied out.
  void SerializeFrontier(const Session&, std::span<std::byte> out,
                         std::size_t offset) const;

  std::shared_ptr<Model> model_;
  std::uint32_t max_context_;
  std::uint32_t vocab_;
  std::size_t private_bytes_;
  std::size_t layer_count_;
  bool use_mtp_;
  std::uint32_t min_drafts_;
  std::uint32_t max_drafts_;
  // Bytes in one row of each row component (varies per attention layer).
  std::vector<std::size_t> row_bytes_;
  cache::ComponentId private_id_;
  cache::Identity identity_;
  std::vector<cache::ComponentDescriptor> descriptors_;
};

}  // namespace gufo::models::gemma4

#endif  // GUFO_MODELS_GEMMA4_CACHE_ADAPTER_HPP_
