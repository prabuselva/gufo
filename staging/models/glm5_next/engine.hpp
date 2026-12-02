#ifndef GUFO_MODELS_GLM5_NEXT_ENGINE_HPP_
#define GUFO_MODELS_GLM5_NEXT_ENGINE_HPP_

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "src/runtime/sampling/sampling.hpp"
#include "staging/models/glm5_next/chat_template.hpp"
#include "staging/models/glm5_next/config.hpp"
#include "staging/models/glm5_next/tokenizer.hpp"
#include "staging/models/glm5_next/vision/prompt.hpp"

namespace gufo::core {
class GgufReader;
class Image;
}  // namespace gufo::core

namespace gufo::models::glm5_next {

struct ModelWeights;

namespace rocm {
class DeviceModel;
class Executor;
class Session;
}  // namespace rocm

namespace vision {
class Encoder;
}  // namespace vision

struct ModelOptions {
  std::uint32_t max_context = 4096;
  // Optional `glm5v` vision mmproj sidecar. When set, the tower is resident
  // and image prompts are supported via EncodeChatVision and the vision Sync.
  std::string vision_model_path;
};

class Session;

/// Gufo-owned API over the ROCm runtime: one resident model with a single
/// session. The executor owns the activation scratch, and every cache (KDA
/// conv rings and recurrent states, latent MLA rows, indexer pool) lives in
/// the one session object, so the model supports exactly one session.
class Model final : public std::enable_shared_from_this<Model> {
public:
  ~Model();
  Model(const Model&) = delete;
  Model& operator=(const Model&) = delete;

  [[nodiscard]] static std::shared_ptr<Model> Load(
      const std::string& model_path, const ModelOptions& options,
      std::string* error_msg = nullptr);

  [[nodiscard]] std::shared_ptr<Session> CreateSession(
      std::uint32_t max_context, std::string* error_msg = nullptr);

  [[nodiscard]] std::vector<std::int32_t> Tokenize(std::string_view text) const;
  [[nodiscard]] std::string Decode(std::span<const std::int32_t> tokens) const;
  [[nodiscard]] std::string TokenText(std::int32_t token) const;
  [[nodiscard]] std::int32_t EosToken() const noexcept;
  [[nodiscard]] bool IsStopToken(std::int32_t token) const noexcept;
  [[nodiscard]] std::uint32_t VocabSize() const noexcept;
  /// True when the checkpoint carries the nextn draft block, making MTP
  /// speculative decoding available.
  [[nodiscard]] bool HasMtp() const noexcept;
  [[nodiscard]] std::uint32_t MaxContext() const noexcept {
    return options_.max_context;
  }
  [[nodiscard]] std::string ModelName() const;
  /// Device bytes held by the loaded model (weights resident at Load).
  [[nodiscard]] std::size_t ResidentBytes() const noexcept;
  /// Cache bytes one session consumes at `context` (caches plus the
  /// capacity-sized selection scratch).
  [[nodiscard]] std::size_t SessionBytes(std::uint32_t context) const noexcept;
  /// Tokens one prefill pass runs (the executor's chunk width).
  [[nodiscard]] std::uint32_t PrefillChunk() const noexcept;
  /// The executor scratch is allocated at Load; nothing is deferred.
  [[nodiscard]] std::size_t DeferredScratchBytes() const noexcept { return 0; }
  [[nodiscard]] const Config& config() const noexcept;
  [[nodiscard]] const GlmTokenizer& tokenizer() const noexcept {
    return *tokenizer_;
  }

  /// Renders a conversation, encodes it, and expands every image marker
  /// into its placeholder span, returning the tokens plus the per-image
  /// slots (pixels + absolute offsets) the vision Sync fills. Requires a
  /// loaded vision tower; returns an empty prompt and fills `error_msg`
  /// otherwise.
  [[nodiscard]] vision::PreparedPrompt EncodeChatVision(
      std::span<const tokenization::ChatMessage> messages,
      std::span<const tokenization::ChatTool> tools,
      const ChatRenderOptions& options, const std::vector<core::Image>& images,
      std::string* error_msg) const;

  /// True when a `glm5v` vision tower was loaded and image prompts work.
  [[nodiscard]] bool HasVision() const noexcept { return vision_ != nullptr; }

private:
  friend class Session;
  Model() = default;

  ModelOptions options_;
  std::shared_ptr<core::GgufReader> reader_;
  std::unique_ptr<ModelWeights> weights_;
  std::unique_ptr<GlmTokenizer> tokenizer_;
  std::unique_ptr<rocm::DeviceModel> device_;
  std::unique_ptr<rocm::Executor> executor_;
  // Optional `glm5v` vision tower: the mmproj sidecar resident on the device.
  std::unique_ptr<vision::Encoder> vision_;
  std::weak_ptr<Session> live_session_;
};

/// The live device planes backing one session's caches, in creation order:
/// `latent`/`pool` hold one plane per DSA layer (latent rows are
/// `kv_lora_rank` binary16 values, pool rows the `[ik | gate]` pairs of
/// `2 * indexer_key_len` F32 values) and the draft block's pair last, when
/// the artifact ships it; `conv`/`kda` hold one plane per KDA layer with
/// fixed per-layer sizes. Raw pointers keep HIP types out of this header;
/// the component-cache adapter copies through them.
struct SessionCacheViews {
  std::uint32_t capacity{0};
  std::vector<void*> latent;
  std::vector<void*> pool;
  std::vector<void*> conv;
  std::vector<void*> kda;
  std::size_t conv_bytes{0};
  std::size_t state_bytes{0};
  /// Writable device row for the draft block's seed hidden (the trunk's
  /// last-row normed output); null only if no trunk scratch exists.
  void* draft_hidden{nullptr};
};

/// One conversation's context. Sync feeds a prompt (appending the tail the
/// session has not seen yet); the caches cannot be truncated mid-history, so
/// any prompt divergence resets and replays it. Evaluate appends one token.
/// The logits of the last token are kept in host order (the executor leaves
/// them on the device; Sync/Evaluate copy them once at the end of the pass).
class Session final {
public:
  ~Session();
  Session(const Session&) = delete;
  Session& operator=(const Session&) = delete;

  /// Makes the session state equal to `prompt`: appends when the current
  /// tokens are a prefix of the prompt, otherwise restarts and replays it.
  /// Returns false on a context overflow (the executor itself aborts on a
  /// HIP failure, so no other failure mode reaches the caller).
  [[nodiscard]] bool Sync(std::span<const std::int32_t> prompt,
                          std::string* error_msg = nullptr);
  /// Vision-aware sync: runs the tower over each slot's pixels, uploads the
  /// image embeddings, and splices them over the token embeddings at the slot
  /// offsets during prefill. Always reprocesses the whole prompt (image rows
  /// cannot be reused from a text-only prefix). An empty `images` defers to
  /// the plain Sync.
  [[nodiscard]] bool Sync(std::span<const std::int32_t> prompt,
                          const std::vector<vision::VisionSlot>& images,
                          std::string* error_msg = nullptr);
  [[nodiscard]] bool Evaluate(std::int32_t token,
                              std::string* error_msg = nullptr);
  struct DecodeResult {
    std::vector<std::int32_t> tokens;
    bool stop{false};
    std::size_t drafted{0};
    std::size_t accepted{0};
  };
  /// Draws the next token, then (with the nextn block enabled) chains up to
  /// k drafts through the draft block, verifies all k + 1 rows in one
  /// batched trunk pass and keeps the longest prefix the trunk agrees with;
  /// a rejection commits the trunk's own correction token but defers its
  /// trunk row into the next round, where it verifies as row 0 at the cost
  /// of one batched row instead of a serial row-pass. Without MTP it samples
  /// and evaluates exactly one token. The committed sequence and the round
  /// statistics land in `result`. While a deferred correction is pending,
  /// `Logits()` is empty (the next-token distribution is not on the host
  /// yet); `Position()`/`ContextSize()` already count the pending token.
  [[nodiscard]] bool DecodeStep(std::size_t max_tokens,
                                sampling::SamplerState& sampler,
                                DecodeResult* result,
                                std::string* error_msg = nullptr,
                                bool stop_at_eos = true);
  [[nodiscard]] std::span<const float> Logits() const noexcept {
    return valid_ && pending_token_ < 0 ? std::span<const float>(logits_)
                                        : std::span<const float>{};
  }
  [[nodiscard]] std::uint32_t Position() const noexcept;
  [[nodiscard]] std::uint32_t ContextSize() const noexcept {
    return static_cast<std::uint32_t>(tokens_.size());
  }
  [[nodiscard]] std::span<const std::int32_t> Tokens() const noexcept {
    return valid_ ? std::span<const std::int32_t>(tokens_)
                  : std::span<const std::int32_t>{};
  }
  void Reset();
  [[nodiscard]] bool IsValid() const noexcept { return valid_; }
  /// Bounds on the per-round MTP draft count. The session starts at `min`
  /// drafts and grows by one after two consecutive fully accepted rounds,
  /// dropping by one on any rejection; `min` == `max` pins the count.
  void SetDraftLimits(std::uint32_t min_drafts, std::uint32_t max_drafts);
  /// Enables the nextn draft cache and speculative decoding for this
  /// session. Must be called before the first Sync: the draft cache is
  /// filled during prompt processing and cannot be rebuilt lazily. A plain
  /// (non-speculative) session leaves it off so prefill skips the draft
  /// block entirely.
  void SetMtpEnabled(bool enabled);

  /// Number of tokens in the session's token ledger (`ContextSize` semantics
  /// while the session is valid). The component-cache runner compares it
  /// against its tracked position to detect a restored session whose caches
  /// were installed but whose ledger was rewound to empty.
  [[nodiscard]] std::size_t TokenLedgerSize() const noexcept {
    return tokens_.size();
  }

  /// The live device cache planes of this session for the component cache.
  /// `draft_hidden` is the executor's writable seed row, valid even before
  /// the session's first run.
  [[nodiscard]] SessionCacheViews CacheViews() const;

  /// Installs a restored frontier as the session state: rewinds the cache
  /// cursors to `rows` committed tokens, clears the token ledger and the
  /// deferred correction, and loads the frontier logits (`logits_count` may
  /// be 0, leaving `Logits()` empty until the next pass). The adapter has
  /// already installed the device rows, KDA state and draft hidden.
  void AdoptRestoredFrontier(std::uint32_t rows, const float* logits,
                             std::uint32_t logits_count);

  /// Seeds the empty ledger of a restored session with the prompt prefix the
  /// restored frontier covers, so the next Sync appends its tail instead of
  /// treating the empty ledger as an early divergence and replaying the
  /// whole prompt. Throws unless the cache position matches the prefix.
  void AdoptKnownPrefix(std::span<const std::int32_t> known);

private:
  friend class Model;
  Session(std::shared_ptr<Model> model, std::unique_ptr<rocm::Session> state,
          std::uint32_t max_context);

  void SyncLogits();
  // Runs a deferred correction token through the trunk (emitting nothing;
  // it was committed when the round deferred it) so cache state and token
  // history realign. No-op without a pending token.
  void FlushPending();

  std::shared_ptr<Model> model_;
  std::unique_ptr<rocm::Session> state_;
  std::uint32_t max_context_;
  std::vector<std::int32_t> tokens_;
  std::vector<float> logits_;
  // Readback scratch for speculative decoding: the draft block's logits and
  // the k + 1 verify rows, copied once per round.
  std::vector<float> draft_logits_;
  std::vector<float> verify_rows_;
  // Device staging buffer for the image embeddings of the last vision Sync,
  // grown on demand and reused across requests.
  float* vision_dev_{nullptr};
  std::size_t vision_dev_cap_{0};
  std::uint32_t draft_min_{1};
  std::uint32_t draft_max_{1};
  std::uint32_t draft_k_{1};
  std::uint32_t draft_streak_{0};
  // Deferred correction token: already committed to the history, sampler
  // and stream but not yet consumed by the trunk; the next speculative
  // round verifies it as row 0. `pending_h_row_` is the accepted row of
  // the deferring round's `verify_hidden()`, i.e. the trunk output at the
  // position preceding the pending token. -1 means none.
  std::int32_t pending_token_{-1};
  std::uint32_t pending_h_row_{0};
  bool mtp_enabled_{false};
  bool valid_{true};
};

}  // namespace gufo::models::glm5_next

#endif  // GUFO_MODELS_GLM5_NEXT_ENGINE_HPP_
