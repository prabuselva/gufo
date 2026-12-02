#ifndef GUFO_MODELS_LING3_FLASH_ENGINE_HPP_
#define GUFO_MODELS_LING3_FLASH_ENGINE_HPP_

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "src/runtime/sampling/sampling.hpp"
#include "src/families/qwen/text/tokenizer.hpp"
#include "staging/models/ling3_0/config.hpp"

namespace gufo::core {
class GgufReader;
}

namespace gufo::models::ling3_0 {

struct ModelWeights;
namespace rocm {
class DeviceModel;
class Executor;
class Session;
}  // namespace rocm

struct ModelOptions {
  std::uint32_t max_context = 4096;
};

class Session;

/// Gufo-owned API over the ROCm runtime: one resident model and independent
/// sessions. The executor is a single shared object (compute is serialized),
/// so sessions share its scratch and own only their recurrent state.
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
  [[nodiscard]] std::size_t ResidentBytes() const noexcept;
  /// Worst-case private device state one session of `context` tokens owns.
  [[nodiscard]] std::size_t SessionBytes(std::uint32_t context) const noexcept;
  /// Device scratch the executor keeps shared across every session.
  [[nodiscard]] std::size_t DeferredScratchBytes() const;

private:
  Model() = default;

  ModelOptions options_;
  std::shared_ptr<core::GgufReader> reader_;
  std::unique_ptr<ModelWeights> weights_;
  std::unique_ptr<tokenization::QwenTokenizer> tokenizer_;
  std::unique_ptr<rocm::DeviceModel> device_;
  std::unique_ptr<rocm::Executor> executor_;

  friend class Session;
};

/// One conversation's context. Sync feeds a prompt (reusing whatever prefix
/// the session already holds), Evaluate appends one token, DecodeStep samples
/// and feeds one token. The logits of the last token are kept. Recurrent
/// state cannot be rewound, so any prompt divergence restarts the session.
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
  /// Bounds on the per-round MTP draft count. The session starts at `min`
  /// drafts and grows by one after two consecutive fully accepted rounds,
  /// dropping by one on any rejection; `min` == `max` pins the count.
  void SetDraftLimits(std::uint32_t min_drafts, std::uint32_t max_drafts);
  /// Enables the MTP draft cache and speculative decoding for this session.
  /// Must be called before the first Sync: the draft cache is filled during
  /// prompt processing and cannot be rebuilt lazily. A plain
  /// (non-speculative) session leaves it off so prefill skips the draft block
  /// entirely.
  void SetMtpEnabled(bool enabled);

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

  /// Device planes of one live session, as void* so this header stays free
  /// of HIP. The row arrays are indexed by layer (null on layers that do not
  /// own the plane); the draft planes are null without an MTP block. Only
  /// the cache adapter consumes these, never across devices.
  struct SessionCacheViews {
    std::vector<void*> mla_kv;
    std::vector<void*> mla_kpe;
    std::vector<void*> kda_conv;
    std::vector<void*> kda_state;
    void* mtp_kv{nullptr};
    void* mtp_kpe{nullptr};
    std::uint32_t num_layers{0};
    std::uint32_t context{0};
  };
  [[nodiscard]] SessionCacheViews CacheViews() const;

  /// Adopts a frontier restored from the component cache: the planes were
  /// written by the adapter, so this only installs the position heads (trunk
  /// and paired draft rows) and the read-back logits, and clears the token
  /// ledger for `AdoptKnownPrefix` to refill.
  void AdoptRestoredFrontier(std::size_t rows, std::size_t mtp_rows,
                             const float* logits, std::size_t logits_count);

  /// Rebuilds the token ledger after a restore without any device work. The
  /// caller must present exactly the restored frontier's tokens; a mismatch
  /// means the ledger and the planes disagree, which is a contract bug.
  void AdoptKnownPrefix(std::span<const std::int32_t> known);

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
  // the verify rows (rocm::Executor::kMaxVerifyRows * vocab).
  std::vector<float> draft_logits_;
  std::vector<float> verify_rows_;
  std::uint32_t draft_min_{1};
  std::uint32_t draft_max_{4};
  std::uint32_t draft_k_{4};
  std::uint32_t draft_streak_{0};
  bool mtp_enabled_{false};
  bool valid_{true};
};

}  // namespace gufo::models::ling3_0

#endif  // GUFO_MODELS_LING3_FLASH_ENGINE_HPP_