#ifndef GUFO_STAGING_INTEGRATION_STAGING_CLI_HPP_
#define GUFO_STAGING_INTEGRATION_STAGING_CLI_HPP_

#include <chrono>
#include <memory>
#include <optional>

#include "gufo/ext/text.hpp"

namespace gufo::core {
class GgufReader;
}

namespace gufo::cli {

// Staging model packages predate the extension registry; when no
// provider claims the architecture, the `gufo prompt` flow is served here.
// Returns nullopt when no staging model claims the architecture; the value
// is the process exit code otherwise.
std::optional<int> StagingRunPrompt(
    const ext::TextPromptOptions& opt, const core::GgufReader& reader,
    std::chrono::steady_clock::time_point model_load_start);

// Serves the `gufo chat` flow for staging models; same claiming rule as
// StagingRunPrompt.
std::optional<int> StagingRunChat(
    const ext::TextPromptOptions& opt, const core::GgufReader& reader,
    std::chrono::steady_clock::time_point model_load_start);

// Serves the `gufo bench` flow for staging models; same claiming rule as
// StagingRunPrompt.
std::optional<int> StagingRunBenchmark(
    const ext::TextBenchOptions& opt,
    const std::shared_ptr<const core::GgufReader>& reader,
    std::chrono::steady_clock::time_point model_load_start);

// Staging-model-only CLI options (--attn-window/--attn-sink) will return when
// staging models are exposed as ext text providers, which is how they will be
// registered after upstream 0.44 replaced the fork CLI parser with the Rust
// dispatcher.

}  // namespace gufo::cli

#endif  // GUFO_STAGING_INTEGRATION_STAGING_CLI_HPP_
