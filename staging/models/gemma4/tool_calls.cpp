#include "staging/models/gemma4/tool_calls.hpp"

#include <cstddef>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "gufo/ext/text.hpp"
#include "src/formats/json/cpp/json.hpp"

namespace gufo::models::gemma4 {

namespace {

// One parsed member as the dialect contract carries it: a string rides as
// text, every other value as its JSON spelling for the host to check.
ScannedToolArgument Argument(const std::string& name, const json::Value& value) {
  ScannedToolArgument argument;
  argument.name = name;
  argument.is_string = value.is_string();
  argument.value = argument.is_string ? value.str() : value.dump();
  return argument;
}

}  // namespace

void ScanGemma4ToolCalls(
    std::string_view text, std::span<const std::string_view>,
    std::vector<ScannedToolCall>* calls,
    std::vector<std::pair<std::size_t, std::size_t>>* spans, bool partial) {
  std::size_t cursor = 0;
  while (true) {
    const auto marker = text.find(kToolCallStart, cursor);
    if (marker == std::string_view::npos)
      break;
    const auto begin = marker + kToolCallStart.size();
    const auto close = text.find(kToolCallEnd, begin);
    if (close == std::string_view::npos) {
      // An unclosed call hides the rest of the turn. While it streams, the
      // members whose value has ended are already final.
      if (!partial)
        break;
      const auto partial_call = ParsePartialToolCall(text.substr(begin));
      if (!partial_call || partial_call->name.empty())
        break;
      ScannedToolCall call;
      call.name = partial_call->name;
      for (const auto& member : partial_call->arguments.members())
        call.arguments.push_back(Argument(member.first, member.second));
      if (partial_call->open_string) {
        call.unfinished = ScannedToolArgument{
            .name = partial_call->open_string->first,
            .value = partial_call->open_string->second,
            .is_string = true,
        };
      }
      calls->push_back(std::move(call));
      break;
    }
    const auto call = ParseToolCall(text.substr(begin, close - begin));
    if (call) {
      if (spans)
        spans->emplace_back(marker, close + kToolCallEnd.size());
      ScannedToolCall scanned;
      scanned.name = call->name;
      for (const auto& member : call->arguments.members())
        scanned.arguments.push_back(Argument(member.first, member.second));
      scanned.valid = true;
      scanned.complete = true;
      calls->push_back(std::move(scanned));
    }
    cursor = close + kToolCallEnd.size();
  }
}

void RegisterToolDialect() {
  ext::RegisterToolDialect({
      // Core compiles the schema directly in the Gemma 4 call spelling; the
      // grammar lives with `format` rather than as a provider syntax.
      .format = sampling::JsonConstraint::ToolFormat::kGemma4,
      .markers = {std::string_view(kToolCallStart)},
      // The call frame is stripped with its span, so nothing echoes behind
      // an accepted call.
      .closers = {},
      .scan_tool_calls = &ScanGemma4ToolCalls,
  });
}

}  // namespace gufo::models::gemma4
