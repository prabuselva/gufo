#ifndef GUFO_MODELS_FLINT_SERVE_RUNNER_HPP_
#define GUFO_MODELS_FLINT_SERVE_RUNNER_HPP_

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

#include "src/serving/text/inference_backend.hpp"
#include "src/serving/text/text_model_runner.hpp"
#include "staging/models/flint/engine.hpp"

namespace gufo::core {
class GgufReader;
}

namespace gufo::models::flint {

#if defined(ENGINE_ENABLE_HIP)

/// Validates the serve configuration and loads the Flint model at
/// `model_path`. Returns nullptr and sets `error` when the configuration
/// is unsupported or the load fails.
[[nodiscard]] std::shared_ptr<Model> LoadServeModel(
    const std::string& model_path, const core::GgufReader& reader,
    std::uint32_t max_context,
    const server::TextSpeculativeConfig& speculative_config,
    std::string* error);

/// Validates the serve configuration for a loaded Flint model and creates
/// its text runner. The device state is shared, so exactly one HTTP
/// session is supported. Returns nullptr and sets `error` when the
/// configuration is unsupported.
[[nodiscard]] std::shared_ptr<server::TextModelRunner> CreateTextRunner(
    std::shared_ptr<Model> model, std::uint32_t max_context,
    std::size_t session_count,
    const server::TextSpeculativeConfig& speculative_config,
    const server::TextDiskCacheConfig& disk_cache_config, std::string* error);

#endif  // defined(ENGINE_ENABLE_HIP)

}  // namespace gufo::models::flint

#endif  // GUFO_MODELS_FLINT_SERVE_RUNNER_HPP_
