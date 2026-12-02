#ifndef GUFO_MODELS_NEMOTRON_H_MOE_CACHE_ADAPTER_HPP_
#define GUFO_MODELS_NEMOTRON_H_MOE_CACHE_ADAPTER_HPP_

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

#include "src/runtime/cache/adapter.hpp"
#include "src/runtime/cache/identity.hpp"
#include "src/runtime/cache/types.hpp"
#include "staging/models/nemotron_h_moe/engine.hpp"

namespace gufo::models::nemotron_h_moe {

/// Each engine session drives the single shared device executor. Its
/// attention layers keep position-major KV rows ([context][2*kvdim], F32)
/// with one half-width of K and one of V interleaved inside every row, so
/// each attention layer is one append-row component of 2*kvdim-sized rows.
/// The mamba layers carry a fixed-size conv history plus one recurrent
/// state per layer; those hold the model's entire history and cannot be
/// rewound, so they travel in the private-state component together with
/// the frontier metadata and the last-token logits, which makes one
/// capture cover every byte a continuation needs. A restored frontier
/// therefore pins the history/state bytes beside the trunk position in its
/// header.
class NemotronCacheAdapter final : public cache::Adapter {
public:
  NemotronCacheAdapter(std::shared_ptr<Model> model, std::uint32_t max_context,
                       cache::Identity identity);

  /// The public session a bound slot drives. Throws if the slot is not
  /// ready (mid-restore, failed, or foreign).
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
  class NemotronCacheSlot;

  [[nodiscard]] NemotronCacheSlot& AsSlot(cache::Slot&) const;
  // Maps a row component id onto its index into row_layers_/row_bytes_/
  // coverage; throws on a private id or a component from another adapter.
  [[nodiscard]] std::size_t RowComponent(cache::ComponentId) const;
  [[nodiscard]] const cache::ComponentDescriptor& Descriptor(
      cache::ComponentId) const;
  // Serializes the requested slice [offset, offset + out.size()) of the
  // private blob (header, per-mamba-layer conv history and recurrent state
  // planes, logits) of a live session. Mamba bytes come straight from the
  // device planes.
  void SerializeFrontier(const Session&, std::span<std::byte> out,
                         std::size_t offset) const;

  // One private-blob source segment covering header bytes [start, end):
  // exactly one source pointer is set - `host` for header/logit bytes,
  // `device` for a mamba plane - and both null means the bytes read as
  // zero.
  struct PrivateSegment {
    std::size_t start;
    std::size_t end;
    const void* host;
    void* device;
  };
  [[nodiscard]] std::vector<PrivateSegment> PrivateSegments(
      const Session&) const;

  std::shared_ptr<Model> model_;
  std::uint32_t max_context_;
  std::uint32_t vocab_;
  std::size_t conv_bytes_;     ///< one mamba layer's conv history
  std::size_t ssm_bytes_;      ///< one mamba layer's recurrent state
  std::size_t mamba_bytes_;    ///< history+state bytes over all mamba layers
  std::size_t private_bytes_;  ///< header + mamba_bytes_ + logits
  std::vector<std::size_t> row_layers_;  ///< attention layer per row component
  std::vector<std::size_t> row_bytes_;   ///< 2 * kvdim * sizeof(float)
  cache::ComponentId private_id_;
  cache::Identity identity_;
  std::vector<cache::ComponentDescriptor> descriptors_;
};

}  // namespace gufo::models::nemotron_h_moe

#endif  // GUFO_MODELS_NEMOTRON_H_MOE_CACHE_ADAPTER_HPP_
