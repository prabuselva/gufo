#ifndef GUFO_MODELS_GEMMA4_TOOL_CALLS_HPP_
#define GUFO_MODELS_GEMMA4_TOOL_CALLS_HPP_

#include <cstddef>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "gufo/ext/text.hpp"
#include "staging/models/gemma4/tool_syntax.hpp"

namespace gufo::models::gemma4 {

/// One call exactly as the model wrote it, before the API surface applies
/// a declared schema.
using ScannedToolCall = ext::ScannedToolCall;
using ScannedToolArgument = ext::ScannedToolArgument;

/// Scans `<|tool_call>call:NAME{...}<tool_call|>` frames. `spans` receives
/// the byte ranges of closed calls; with `partial`, the one unfinished call
/// ends the list, carrying only the members whose value has ended and the
/// open string value, if any.
void ScanGemma4ToolCalls(
    std::string_view text, std::span<const std::string_view> markers,
    std::vector<ScannedToolCall>* calls,
    std::vector<std::pair<std::size_t, std::size_t>>* spans = nullptr,
    bool partial = false);

/// Registers the Gemma 4 dialect under the identity of its built-in core
/// grammar. Call before any runner is created.
void RegisterToolDialect();

}  // namespace gufo::models::gemma4

#endif  // GUFO_MODELS_GEMMA4_TOOL_CALLS_HPP_
