#ifndef GUFO_MODELS_QWEN36_A3B_ENGINE_HPP_
#define GUFO_MODELS_QWEN36_A3B_ENGINE_HPP_

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "src/runtime/sampling/sampling.hpp"
#include "src/families/qwen/text/tokenizer.hpp"
#include "src/families/qwen/vision/encoder.hpp"
#include "src/families/qwen/vision/prompt.hpp"
#include "staging/models/qwen36_a3b/config.hpp"

namespace gufo::core {
class GgufReader;
}

namespace gufo::models::qwen36_a3b {

struct ModelWeights;
namespace rocm {
class DeviceModel;
class Executor;
class Session;
}  // namespace rocm

struct ModelOptions {
  std::uint32_t max_context = 4096;
  // Opt-in prefill attention sparsity: restrict each prefill query to the last
  // `attn_window` keys plus the first `attn_sink`. 0 disables sparsity (dense).
  std::uint32_t attn_window = 0;
  std::uint32_t attn_sink = 0;
  // Optional Qwen vision sidecar (`mmproj-BF16.gguf`). Empty leaves image
  // input disabled; a non-empty path enables the shared Qwen3.8 ViT encoder
  // projecting into the model's hidden width.
  std::string vision_model_path;
};

class Session;

// Draft count calibrated for MTP speculative decoding on gfx1151: a pinned
// k-sweep over greedy generation (pp2048/tg256) peaks at 2 drafts per verify
// round; wider chains rarely advance past position 2 and spend more verify
// rows than the accepted drafts save (docs/build_optimized_kernels/STATUS.md,
// item 4.3). Explicit --draft-tokens requests still reach SetDraftLimits.
inline constexpr std::uint32_t kMtpCalibratedMaxDrafts = 2U;

/// Gufo-owned API over the ROCm runtime: one resident model and one session
/// with independent context state. The Qwen3.6-35B-A3B executor is a single
/// shared object, so the model supports exactly one session.
class Model final : public std::enable_shared_from_this<Model> {
public:
  ~Model();
  Model(const Model&) = delete;
  Model& operator=(const Model&) = delete;

  [[nodiscard]] static std::shared_ptr<Model> Load(
      const std::string& model_path, const ModelOptions& options,
      std::string* error_msg = nullptr);

  [[nodiscard]] std::unique_ptr<Session> CreateSession(
      std::uint32_t max_context, std::string* error_msg = nullptr);

  [[nodiscard]] std::vector<std::int32_t> Tokenize(std::string_view text) const;
  [[nodiscard]] std::string Decode(std::span<const std::int32_t> tokens) const;
  [[nodiscard]] std::string TokenText(std::int32_t token) const;
  [[nodiscard]] std::int32_t EosToken() const noexcept;
  [[nodiscard]] bool IsStopToken(std::int32_t token) const noexcept;
  [[nodiscard]] std::uint32_t VocabSize() const noexcept;
  [[nodiscard]] bool HasMtp() const noexcept;
  [[nodiscard]] std::uint32_t MaxContext() const noexcept {
    return options_.max_context;
  }
  [[nodiscard]] std::string ModelName() const;
  [[nodiscard]] const Config& config() const noexcept;
  [[nodiscard]] const tokenization::QwenTokenizer& tokenizer() const noexcept {
    return *tokenizer_;
  }
  [[nodiscard]] const std::shared_ptr<qwen::vision::Encoder>& VisionEncoder()
      const noexcept {
    return vision_;
  }
  [[nodiscard]] std::size_t ResidentBytes() const noexcept;
  /// Worst-case private device state one session of `context` tokens owns.
  [[nodiscard]] std::size_t SessionBytes(std::uint32_t context) const noexcept;
  /// Device scratch the executor keeps shared across every session.
  [[nodiscard]] std::size_t DeferredScratchBytes() const;
  /// Tokens one batched prefill pass consumes; longer spans are processed in
  /// chunks of this size. The serve scheduling profile and the component-
  /// cache prefill plan use it so checkpoints land on chunk ends.
  [[nodiscard]] std::uint32_t PrefillChunk() const noexcept;

private:
  Model() = default;

  ModelOptions options_;
  std::shared_ptr<core::GgufReader> reader_;
  std::unique_ptr<ModelWeights> weights_;
  std::unique_ptr<tokenization::QwenTokenizer> tokenizer_;
  std::shared_ptr<qwen::vision::Encoder> vision_;
  std::unique_ptr<rocm::DeviceModel> device_;
  std::unique_ptr<rocm::Executor> executor_;

  friend class Session;
};

/// One conversation's context. Sync feeds a prompt (reusing whatever prefix
/// the session already holds), Evaluate appends one token, DecodeStep samples
/// and feeds one token. The logits of the last token are kept.
class Session final {
public:
  ~Session();
  Session(const Session&) = delete;
  Session& operator=(const Session&) = delete;

  /// Makes the session state equal to `prompt`: keeps the longest common
  /// prefix with the current tokens, reprocesses the rest.
  [[nodiscard]] bool Sync(std::span<const std::int32_t> prompt,
                          std::string* error_msg = nullptr);
  [[nodiscard]] bool Evaluate(std::int32_t token,
                              std::string* error_msg = nullptr);
  struct DecodeResult {
    std::vector<std::int32_t> tokens;
    bool stop{false};
    std::size_t drafted{0};
    std::size_t accepted{0};
  };
  /// Samples one token from the current logits, checks for stop, then feeds
  /// the token. The logits of the new last token are kept.
  [[nodiscard]] bool DecodeStep(std::size_t max_tokens,
                                sampling::SamplerState& sampler,
                                DecodeResult* result,
                                std::string* error_msg = nullptr,
                                bool stop_at_eos = true);
  [[nodiscard]] std::span<const float> Logits() const noexcept {
    return valid_ ? std::span<const float>(logits_) : std::span<const float>{};
  }
  [[nodiscard]] std::uint32_t Position() const noexcept;
  [[nodiscard]] std::uint32_t ContextSize() const noexcept;
  [[nodiscard]] std::span<const std::int32_t> Tokens() const noexcept {
    return valid_ ? std::span<const std::int32_t>(tokens_)
                  : std::span<const std::int32_t>{};
  }
  void Reset();
  [[nodiscard]] bool IsValid() const noexcept { return valid_; }

  /// Tokens ledger length, independent of the device position: the cache
  /// adapter compares it against the runner's prompt offset to tell a
  /// restored or reset session (empty ledger) from one that already replayed
  /// the prefix.
  [[nodiscard]] std::size_t TokenLedgerSize() const noexcept {
    return tokens_.size();
  }
  /// Rows held by the MTP draft caches. It trails `Position()` by the tokens
  /// of the newest accepted-but-undrafted step, or stays 0 while the session
  /// runs plain, so the cache adapter carries it per-component.
  [[nodiscard]] std::uint32_t MTPPosition() const noexcept;

  /// Device planes of one live session, as raw pointers so this header stays
  /// free of HIP. The arrays are indexed by layer: `k_cache`/`v_cache` are
  /// null on Gated DeltaNet layers, `gdn_state`/`gdn_history` null on full
  /// attention layers, and the draft planes null without an MTP block. Only
  /// valid while the session is; the FP16 KV mirrors are derived data and
  /// intentionally absent (see the executor for the restore contract).
  struct SessionCacheViews {
    std::uint32_t num_layers{0};
    std::uint32_t context{0};
    std::vector<float*> k_cache;
    std::vector<float*> v_cache;
    std::vector<float*> gdn_state;
    std::vector<float*> gdn_history;
    float* mtp_k{nullptr};
    float* mtp_v{nullptr};
    float* mtp_prev_hidden{nullptr};
  };
  [[nodiscard]] SessionCacheViews CacheViews() const;
  /// Regenerates the FP16 KV mirrors from the session's FP32 planes over
  /// trunk rows `[0, rows)` and draft rows `[0, mtp_rows)`; a restore calls
  /// it after installing the FP32 rows, before adopting the frontier.
  void RefreshF16Mirrors(std::size_t rows, std::size_t mtp_rows);
  /// Makes the session state equal to a frontier the adapter installed
  /// directly into the device planes: rewinds the trunk and draft heads to
  /// `rows`/`mtp_rows`, clears the token ledger (the runner refills it
  /// through `AdoptKnownPrefix` from the prompt the frontier belongs to),
  /// and publishes `logits` as the frontier logits when given. A null logits
  /// view leaves the session without a decodable head, which is the state
  /// between `BeginRestore` and the private component arriving.
  void AdoptRestoredFrontier(std::size_t rows, std::size_t mtp_rows,
                             const float* logits, std::size_t logits_count);
  /// Refills the token ledger to match a restored frontier without running a
  /// forward. Throws unless the ledger length equals the trunk head.
  void AdoptKnownPrefix(std::span<const std::int32_t> known);
  /// Bounds on the per-round MTP draft count. The session starts at `max`
  /// drafts, grows while drafts keep being fully accepted and shrinks on
  /// rejections down to `min`; `min` == `max` pins the count.
  void SetDraftLimits(std::uint32_t min_drafts, std::uint32_t max_drafts);
  /// Enables the MTP draft cache and speculative decoding for this session.
  /// Must be called before the first Sync: the draft cache is filled during
  /// prefill and cannot be rebuilt lazily. A plain (non-speculative) session
  /// leaves it off so prefill skips the draft block entirely.
  void SetMtpEnabled(bool enabled);
  /// Installs the vision prompt (image embeddings + MRoPE layout) for the next
  /// Sync. Must be called before Sync whenever the prompt carries images; a
  /// null prompt clears any previously installed vision state.
  void ConfigureVision(std::shared_ptr<const qwen::vision::Prompt> prompt);

private:
  friend class Model;
  Session(std::shared_ptr<Model> model, std::unique_ptr<rocm::Session> session);

  std::shared_ptr<Model> model_;
  std::unique_ptr<rocm::Session> session_;
  // Shared executor that runs every forward; owned by model_, which outlives
  // this session. Kept as a raw pointer for the scratch/logit accessors.
  rocm::Executor* executor_;
  std::vector<std::int32_t> tokens_;
  std::vector<float> logits_;
  // Readback scratch for speculative decoding: the draft block's logits and
  // the verify rows (kMaxVerifyRows * vocab).
  std::vector<float> draft_logits_;
  std::vector<float> verify_rows_;
  std::uint32_t draft_min_{1};
  std::uint32_t draft_max_{kMtpCalibratedMaxDrafts};
  std::uint32_t draft_k_{kMtpCalibratedMaxDrafts};
  bool valid_{true};
  // cache_identity of the vision prompt currently installed, so a switch to a
  // different (or empty) image set resets the session instead of reusing stale
  // image-pad KV rows.
  std::vector<std::uint8_t> image_identity_;
};

}  // namespace gufo::models::qwen36_a3b

#endif  // GUFO_MODELS_QWEN36_A3B_ENGINE_HPP_