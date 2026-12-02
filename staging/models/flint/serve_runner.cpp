#include "staging/models/flint/serve_runner.hpp"

#if defined(ENGINE_ENABLE_HIP)

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "src/runtime/cache/adapter.hpp"
#include "src/runtime/cache/identity.hpp"
#include "src/serving/text/text_generation_backend.hpp"
#include "src/serving/text/text_model_runner.hpp"
#include "src/formats/gguf/cpp/gguf_reader.hpp"
#include "src/runtime/hip/component_cache_resources.hpp"
#include "staging/models/flint/cache_adapter.hpp"
#include "staging/models/flint/chat_template.hpp"

namespace gufo::models::flint {
namespace {

using server::ChatRequest;
using server::TextModelRunner;
using server::TextPreparedPrompt;
using server::TextPromptContext;
using server::TextRunnerState;
using server::TextRunnerToken;

constexpr std::string_view kFlintStateAbi = "flint-cache-v1";
constexpr std::size_t kPrefillChunk = 4096;

void SetError(std::string* error, std::string message) {
  if (error != nullptr) {
    *error = std::move(message);
  }
}

std::vector<std::int32_t> EngineTokens(
    std::span<const TextRunnerToken> tokens) {
  std::vector<std::int32_t> converted;
  converted.reserve(tokens.size());
  for (const TextRunnerToken token : tokens) {
    if (token > static_cast<TextRunnerToken>(
                    std::numeric_limits<std::int32_t>::max())) {
      throw std::invalid_argument("Flint token ID exceeds engine range");
    }
    converted.push_back(static_cast<std::int32_t>(token));
  }
  return converted;
}

/// Canonical compatibility bytes: the restored state's meaning depends on the
/// artifact, its architecture scalars and the serving context, so two loads
/// only share cached rows when every one of them matches.
cache::Identity FlintCompatibilityIdentity(const Model& model,
                                           std::uint32_t max_context) {
  const Config& c = model.config();
  cache::Identity id;
  const auto put = [&id](std::uint64_t value) {
    for (int i = 0; i < 8; ++i)
      id.push_back(static_cast<std::uint8_t>((value >> (8 * i)) & 0xFFu));
  };
  for (const char ch : kFlintStateAbi)
    id.push_back(static_cast<std::uint8_t>(ch));
  const std::string name = model.ModelName();
  for (const char ch : name)
    id.push_back(static_cast<std::uint8_t>(ch));
  put(c.num_layers);
  put(c.vocab_size);
  put(c.AttentionKvDim());
  put(c.head_dim);
  put(c.context_length);
  put(max_context);
  return id;
}

/// A runner state bound to the cache's execution slot. The component cache
/// owns the slot and drives restore/capture through the adapter; the state
/// only drives generation on the slot's session and releases the slot back to
/// the adapter when the host discards it.
class FlintTextRunnerState final : public TextRunnerState {
public:
  FlintTextRunnerState(Session& session, cache::Adapter& adapter,
                       cache::Slot& slot)
      : session_(&session),
        adapter_(&adapter),
        slot_(&slot),
        position_(session.Position()) {}

  void Invalidate() noexcept override {
    (void)adapter_->Invalidate(*slot_);
    position_ = 0;
  }

  [[nodiscard]] Session& session() const { return *session_; }
  [[nodiscard]] std::size_t position() const noexcept { return position_; }
  void set_position(std::size_t position) noexcept { position_ = position; }

private:
  Session* session_;
  cache::Adapter* adapter_;
  cache::Slot* slot_;
  std::size_t position_{0};
};

FlintTextRunnerState& RequireFlintState(TextRunnerState& state) {
  auto* runner = dynamic_cast<FlintTextRunnerState*>(&state);
  if (runner == nullptr) {
    throw std::logic_error("text runner state is not Flint");
  }
  return *runner;
}

const FlintTextRunnerState& RequireFlintState(const TextRunnerState& state) {
  const auto* runner = dynamic_cast<const FlintTextRunnerState*>(&state);
  if (runner == nullptr) {
    throw std::logic_error("text runner state is not Flint");
  }
  return *runner;
}

/// Serial runner for Flint. The model owns one shared executor whose KV
/// caches hold the only session state, so the cache creates exactly one slot.
class FlintTextRunner final : public TextModelRunner {
public:
  FlintTextRunner(std::shared_ptr<Model> model, std::uint32_t max_context)
      : model_(std::move(model)),
        max_context_(max_context),
        identity_(FlintCompatibilityIdentity(*model_, max_context)) {}

  // Grammar-constrained decoding needs token-level pieces: a greedy-merge
  // tokenizer otherwise hides the native delimiters behind merges the
  // sampler cannot validate against the grammar.
  [[nodiscard]] std::shared_ptr<const sampling::ConstraintVocabulary>
  BuildConstraintVocabulary() const override {
    return std::make_shared<const sampling::ConstraintVocabulary>(
        model_->tokenizer().GetVocabSize(), [this](std::uint32_t id) {
          const auto& tokenizer = model_->tokenizer();
          return sampling::ConstraintVocabulary::Piece{
              tokenizer.DecodeTokenCopy(id), tokenizer.IsStopToken(id)};
        });
  }

  [[nodiscard]] server::TextRunnerDescriptor Descriptor() const override {
    return {
        .model_id = model_->ModelName(),
        .state_abi = std::string(kFlintStateAbi),
        .max_context = max_context_,
        .capabilities =
            server::TextRunnerCapabilities{
                .incremental_prefill = true,
                .final_token_advance_required = false,
                .incremental_text_is_exact = true,
                .prefix_reuse = true,
                .prefill_alignment = 1,
            },
        .scheduling =
            ext::TextSchedulingProfile{
                .pass_tokens =
                    std::min<std::size_t>(kPrefillChunk, max_context_),
                .max_layer_groups = 1,
                .max_yield_decode_width = 1,
            },
    };
  }

  [[nodiscard]] server::TextRunnerResourceClaim ResourceClaim() const override {
    std::size_t free_bytes = 0;
    std::size_t total_bytes = 0;
    std::optional<std::size_t> capacity;
    if (hipMemGetInfo(&free_bytes, &total_bytes) == hipSuccess) {
      const auto deferred = model_->DeferredScratchBytes();
      capacity = free_bytes > deferred ? free_bytes - deferred : 0;
    }
    return {
        .resident_weights_bytes = model_->ResidentBytes(),
        .state_capacity_bytes = capacity,
        .per_request_state_bytes = model_->SessionBytes(max_context_),
        .temporary_scratch_bytes = 0,
        .retained_snapshot_capacity_bytes = server::HostSnapshotBudgetBytes(),
        .retained_snapshot_ceiling_bytes = server::HostSnapshotCeilingBytes(),
        .requires_device_runtime_lock = true,
    };
  }

  [[nodiscard]] std::vector<server::TextExecutionPlan> SupportedPlans()
      const override {
    return {
        {.kind = server::TextExecutionPlanKind::kSerial, .physical_width = 1}};
  }

  [[nodiscard]] std::unique_ptr<server::ComponentCacheResources>
  CreateComponentCacheResources(cache::ResourceLedger& ledger,
                                std::size_t) const override {
    return hip::CreateHipComponentCacheResources(
        std::make_unique<FlintCacheAdapter>(model_, max_context_, identity_),
        ledger,
        {[] { return server::HostSnapshotCeilingBytes(); },
         [](std::string_view) {}, [](std::string_view) {}});
  }

  [[nodiscard]] std::unique_ptr<TextRunnerState> BindComponentState(
      cache::Adapter& adapter, cache::Slot& slot) const override {
    auto& flint = dynamic_cast<FlintCacheAdapter&>(adapter);
    return std::make_unique<FlintTextRunnerState>(flint.GetSession(slot),
                                                  adapter, slot);
  }

  void ReconcileComponentState(TextRunnerState& state,
                               std::size_t position) const override {
    RequireFlintState(state).set_position(position);
  }

  [[nodiscard]] bool HasDecodeFrontier(
      const TextRunnerState& state) const override {
    return !RequireFlintState(state).session().Logits().empty();
  }

  [[nodiscard]] std::vector<TextRunnerToken> Tokenize(
      std::string_view text) const override {
    return model_->tokenizer().Encode(text);
  }

  [[nodiscard]] std::optional<std::vector<TextRunnerToken>> RenderAndTokenize(
      const ChatRequest& request) const override {
    const auto prompt = RenderChat(
        request.messages, true,
        request.tool_choice == ChatRequest::ToolChoice::kNone
            ? std::span<const tokenization::ChatTool>{}
            : std::span<const tokenization::ChatTool>{request.tools});
    if (!prompt.has_value()) {
      return std::nullopt;
    }
    return model_->tokenizer().Encode(*prompt);
  }

  [[nodiscard]] std::optional<TextPreparedPrompt> PreparePrompt(
      const ChatRequest& request) const override {
    for (const auto& message : request.messages) {
      if (!message.images.empty()) {
        throw std::invalid_argument("model does not support image input");
      }
    }
    const auto tools =
        request.tool_choice == ChatRequest::ToolChoice::kNone
            ? std::span<const tokenization::ChatTool>{}
            : std::span<const tokenization::ChatTool>{request.tools};
    const auto rendered = RenderChat(request.messages, true, tools);
    if (!rendered.has_value()) {
      return std::nullopt;
    }
    auto tokens = model_->tokenizer().Encode(*rendered);
    // The assistant turn framing is mutable, so the prompt rendered before
    // it opens is the checkpoint boundary a rewritten turn reuses.
    std::size_t stable = 0;
    if (const auto frozen = RenderChat(request.messages, false, tools);
        frozen.has_value()) {
      const auto prefix = model_->tokenizer().Encode(*frozen);
      if (prefix.size() < tokens.size() &&
          std::ranges::equal(prefix, std::span<const TextRunnerToken>(tokens)
                                         .first(prefix.size())))
        stable = prefix.size();
    }
    return TextPreparedPrompt{std::move(tokens), {}, stable};
  }

  [[nodiscard]] std::string Decode(
      std::span<const TextRunnerToken> tokens) const override {
    return model_->Decode(EngineTokens(tokens));
  }

  void PreparePrefixReuse(
      TextRunnerState& state,
      std::span<const TextRunnerToken> prefix) const override {
    const auto& runner = RequireFlintState(state);
    if (runner.position() != prefix.size()) {
      throw std::logic_error("Flint reused prefix does not match checkpoint");
    }
  }

  [[nodiscard]] server::TextPrefillStep Prefill(
      TextRunnerState& state, std::span<const TextRunnerToken> prompt,
      std::size_t offset, std::size_t max_input_tokens) const override {
    auto& runner = RequireFlintState(state);
    if (offset != runner.position()) {
      throw std::logic_error(
          "Flint prefill offset does not match retained state");
    }
    if (offset >= prompt.size()) {
      throw std::logic_error("Flint prefill has no remaining input");
    }
    std::string error;
    // A restored frontier wrote the KV rows and the logits head but not the
    // session's token ledger; seed it so Sync appends the prompt tail instead
    // of treating the empty ledger as a divergence and replaying from zero.
    if (runner.session().ContextSize() < offset) {
      runner.session().AdoptKnownPrefix(EngineTokens(prompt.first(offset)));
    }
    const std::size_t consumed =
        std::min<std::size_t>(max_input_tokens, prompt.size() - offset);
    const std::size_t next_position = offset + consumed;
    const auto prefix = EngineTokens(prompt.first(next_position));
    if (!runner.session().Sync(prefix, &error)) {
      runner.set_position(0);
      throw std::runtime_error("Flint prefill failed: " + error);
    }
    runner.set_position(next_position);
    return {
        .consumed_tokens = consumed,
        .decode_ready = next_position == prompt.size(),
    };
  }

  [[nodiscard]] server::TextDecodeSelection SelectNext(
      TextRunnerState& state, sampling::SamplerState& sampler) const override {
    auto& runner = RequireFlintState(state);
    if (runner.position() >= max_context_) {
      return {.stop = true, .piece = {}};
    }
    const auto logits = runner.session().Logits();
    if (logits.empty()) {
      throw std::runtime_error("Flint token selection has no logits");
    }
    const auto token = static_cast<std::int32_t>(sampler.Sample(logits));
    if (model_->IsStopToken(token)) {
      return {.stop = true, .token = 0, .piece = {}};
    }
    return {
        .stop = false,
        .token = static_cast<TextRunnerToken>(token),
        .piece = model_->TokenText(token),
    };
  }

  void Advance(TextRunnerState& state, TextRunnerToken token) const override {
    if (token > static_cast<TextRunnerToken>(
                    std::numeric_limits<std::int32_t>::max())) {
      throw std::invalid_argument("Flint token ID exceeds engine range");
    }
    auto& runner = RequireFlintState(state);
    std::string error;
    if (!runner.session().Evaluate(static_cast<std::int32_t>(token), &error)) {
      throw std::runtime_error("Flint decode failed: " + error);
    }
    runner.set_position(runner.position() + 1);
  }

  [[nodiscard]] std::size_t CheckpointPosition(
      const TextRunnerState& state) const override {
    return RequireFlintState(state).position();
  }

private:
  std::shared_ptr<Model> model_;
  std::uint32_t max_context_;
  cache::Identity identity_;
};

}  // namespace

std::shared_ptr<Model> LoadServeModel(
    const std::string& model_path, const core::GgufReader& reader,
    std::uint32_t max_context,
    const server::TextSpeculativeConfig& speculative_config,
    std::string* error) {
  if (speculative_config.backend != server::TextSpeculativeBackend::kDisabled) {
    SetError(error, "Flint HTTP models do not support speculative decoding");
    return nullptr;
  }
  std::string load_error;
  auto model = Model::Load(model_path, ModelOptions{.max_context = max_context},
                           &load_error);
  if (model == nullptr) {
    SetError(error, "Failed to create Flint model: " + load_error);
    return nullptr;
  }
  return model;
}

std::shared_ptr<TextModelRunner> CreateTextRunner(
    std::shared_ptr<Model> model, std::uint32_t max_context,
    std::size_t session_count,
    const server::TextSpeculativeConfig& speculative_config,
    const server::TextDiskCacheConfig& disk_cache_config, std::string* error) {
  if (session_count != 1) {
    SetError(
        error,
        "Flint serves one session: its KV caches live in the single shared "
        "device executor (--sessions 1)");
    return nullptr;
  }
  if (max_context == 0 || max_context > model->MaxContext()) {
    SetError(error, "HTTP context exceeds the loaded Flint model context");
    return nullptr;
  }
  if (speculative_config.backend != server::TextSpeculativeBackend::kDisabled) {
    SetError(error, "Flint HTTP models do not support speculative decoding");
    return nullptr;
  }
  if (!disk_cache_config.directory.empty()) {
    SetError(error, "Flint HTTP models do not support the disk cache");
    return nullptr;
  }
  return std::make_shared<FlintTextRunner>(std::move(model), max_context);
}

}  // namespace gufo::models::flint

#endif  // defined(ENGINE_ENABLE_HIP)
