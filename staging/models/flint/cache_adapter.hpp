#ifndef GUFO_MODELS_FLINT_CACHE_ADAPTER_HPP_
#define GUFO_MODELS_FLINT_CACHE_ADAPTER_HPP_

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

#include "src/runtime/cache/adapter.hpp"
#include "src/runtime/cache/identity.hpp"
#include "src/runtime/cache/types.hpp"
#include "staging/models/flint/engine.hpp"

namespace gufo::models::flint {

/// A single shared device executor holds one session's whole state: the K/V
/// rows of every layer plus the last-token logits. The component cache stores
/// that as row components (K then V per layer, one per device plane) followed
/// by one private-state component carrying the frontier metadata and logits.
/// Every layer keeps plain absolute rows in the executor, so all row
/// components are kAppendRows; the sliding-window layers simply retain more
/// rows than a continuation re-reads. The single session means the model
/// refuses a second slot - the runner keeps `--sessions 1`.
class FlintCacheAdapter final : public cache::Adapter {
public:
  FlintCacheAdapter(std::shared_ptr<Model> model, std::uint32_t max_context,
                    cache::Identity identity);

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
  class FlintCacheSlot;

  [[nodiscard]] FlintCacheSlot& AsSlot(cache::Slot&) const;
  // Maps a row component id onto its device plane/offset; throws on a private
  // id or a component from another adapter.
  [[nodiscard]] cache::Rows RowComponent(cache::ComponentId) const;
  [[nodiscard]] const cache::ComponentDescriptor& Descriptor(
      cache::ComponentId) const;
  // Serializes the private frontier (header + logits) of a live session into
  // `out` (private_bytes long); only the requested slice is copied out.
  void SerializeFrontier(const Session&, std::span<std::byte> out,
                         std::size_t offset) const;

  std::shared_ptr<Model> model_;
  std::uint32_t max_context_;
  std::uint32_t vocab_;
  std::size_t row_bytes_;
  std::size_t private_bytes_;
  std::size_t layer_count_;
  cache::ComponentId private_id_;
  cache::Identity identity_;
  std::vector<cache::ComponentDescriptor> descriptors_;
};

}  // namespace gufo::models::flint

#endif  // GUFO_MODELS_FLINT_CACHE_ADAPTER_HPP_
