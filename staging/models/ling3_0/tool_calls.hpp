#ifndef GUFO_MODELS_LING3_FLASH_TOOL_CALLS_HPP_
#define GUFO_MODELS_LING3_FLASH_TOOL_CALLS_HPP_

#include <cstddef>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "gufo/ext/text.hpp"
#include "staging/models/ling3_0/tool_syntax.hpp"

namespace gufo::models::ling3_0 {

/// One call exactly as the model wrote it, before the API surface applies
/// a declared schema.
using ScannedToolCall = ext::ScannedToolCall;
using ScannedToolArgument = ext::ScannedToolArgument;

/// Scans `<tool_call>name<arg_key>key</arg_key><arg_value>value</arg_value>
/// </tool_call>` frames. `spans` receives the byte ranges of closed calls;
/// with `partial`, the one unfinished call ends the list, carrying the
/// arguments whose frame has ended and the open value, if any.
void ScanLing3ToolCalls(
    std::string_view text, std::span<const std::string_view> markers,
    std::vector<ScannedToolCall>* calls,
    std::vector<std::pair<std::size_t, std::size_t>>* spans = nullptr,
    bool partial = false);

/// Registers the Ling 3.0 dialect under the identity of its native call
/// frame. Call before any runner is created.
void RegisterToolDialect();

}  // namespace gufo::models::ling3_0

#endif  // GUFO_MODELS_LING3_FLASH_TOOL_CALLS_HPP_
