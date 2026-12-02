#include "staging/models/ling3_0/tool_calls.hpp"

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "gufo/ext/text.hpp"
#include "src/formats/json/cpp/json.hpp"

namespace gufo::models::ling3_0 {

namespace {

constexpr std::string_view kKeyOpen = kToolArgKeyStart;
constexpr std::string_view kKeyClose = kToolArgKeyEnd;
constexpr std::string_view kValueOpen = kToolArgValueStart;
constexpr std::string_view kValueClose = kToolArgValueEnd;

std::string_view Trim(std::string_view text) {
  while (!text.empty() &&
         std::isspace(static_cast<unsigned char>(text.front())))
    text.remove_prefix(1);
  while (!text.empty() &&
         std::isspace(static_cast<unsigned char>(text.back())))
    text.remove_suffix(1);
  return text;
}

bool ValidToolName(std::string_view name) {
  // The Chat Completions API admits [a-zA-Z0-9_-]; the same validity keeps a
  // Ling opener mentioned in prose from being parsed as a call.
  return !name.empty() &&
         std::ranges::all_of(name, [](char byte) {
           return (byte >= 'a' && byte <= 'z') ||
                  (byte >= 'A' && byte <= 'Z') ||
                  (byte >= '0' && byte <= '9') || byte == '_' || byte == '-';
         });
}

// Hold a possible closing delimiter until its next byte disambiguates it.
std::string_view BeforePartialDelimiter(std::string_view value,
                                        std::string_view delimiter) {
  for (auto size = std::min(value.size(), delimiter.size()); size > 0; --size)
    if (delimiter.starts_with(value.substr(value.size() - size)))
      return value.substr(0, value.size() - size);
  return value;
}

// Models write Python's True, False and None where JSON asks for true,
// false and null, as the core's Qwen parser and Rust pipeline convert them.
std::string PythonLiteralsToJson(std::string_view value) {
  std::string out;
  out.reserve(value.size());
  bool in_string = false;
  for (std::size_t i = 0; i < value.size();) {
    const char c = value[i];
    if (in_string) {
      const std::size_t length =
          c == '\\' && i + 1 < value.size() ? 2 : 1;
      out += value.substr(i, length);
      in_string = c != '"';
      i += length;
      continue;
    }
    if (std::isalpha(static_cast<unsigned char>(c)) == 0) {
      out += c;
      in_string = c == '"';
      ++i;
      continue;
    }
    std::size_t word_end = i;
    while (word_end < value.size() &&
           (std::isalnum(static_cast<unsigned char>(value[word_end])) != 0 ||
            value[word_end] == '_')) {
      ++word_end;
    }
    const auto word = value.substr(i, word_end - i);
    out += word == "True"    ? std::string_view{"true"}
           : word == "False" ? std::string_view{"false"}
           : word == "None"  ? std::string_view{"null"}
                             : word;
    i = word_end;
  }
  return out;
}

std::optional<json::Value> TryParseJson(std::string_view value) noexcept {
  try {
    return json::parse(value);
  } catch (...) {
    return std::nullopt;
  }
}

// The member as the dialect contract carries it. Without the declared tool
// at hand, anything that spells a JSON or Python literal rides typed for
// the host to check against the schema, and the rest rides as text.
ScannedToolArgument Argument(std::string_view name, std::string_view raw) {
  const auto spelled = Trim(raw);
  const auto typed = TryParseJson(spelled);
  if (typed && !typed->is_string())
    return {.name = std::string(name), .value = std::string(spelled),
            .is_string = false};
  const auto converted = PythonLiteralsToJson(spelled);
  const auto literal = TryParseJson(converted);
  if (literal && !literal->is_string())
    return {.name = std::string(name), .value = std::move(converted),
            .is_string = false};
  return {.name = std::string(name), .value = std::string(raw),
          .is_string = true};
}

}  // namespace

void ScanLing3ToolCalls(
    std::string_view text, std::span<const std::string_view>,
    std::vector<ScannedToolCall>* calls,
    std::vector<std::pair<std::size_t, std::size_t>>* spans, bool partial) {
  std::size_t cursor = 0;
  while ((cursor = text.find(kToolCallStart, cursor)) !=
         std::string_view::npos) {
    const auto marker_begin = cursor;
    const auto begin = cursor + kToolCallStart.size();
    cursor = begin;  // A malformed call may be followed by a valid call.
    auto body = text.substr(begin);
    const auto consume = [&](std::string_view tag) {
      body = Trim(body);
      if (!body.starts_with(tag))
        return false;
      body.remove_prefix(tag.size());
      return true;
    };
    // The name occupies the text between the opener and the first newline
    // (instruction framing) or tag (history framing, where the template
    // concatenates the name and `<arg_key>` without a newline).
    const auto line_end = body.find('\n');
    const auto tag_end = body.find('<');
    const auto name_end =
        tag_end != std::string_view::npos &&
                (line_end == std::string_view::npos || tag_end < line_end)
            ? tag_end
            : line_end;
    if (name_end == std::string_view::npos)
      continue;  // A streamed name stays invisible until its line ends.
    ScannedToolCall call;
    call.name = std::string(Trim(body.substr(0, name_end)));
    // A newline is framing; a `<` is the first tag's own character.
    body.remove_prefix(name_end + (body[name_end] == '\n' ? 1 : 0));
    if (!ValidToolName(call.name))
      continue;
    bool valid = true;
    std::optional<ScannedToolArgument> open_value;
    while (consume(kKeyOpen)) {
      const auto key_end = body.find(kKeyClose);
      if (key_end == std::string_view::npos) {
        valid = false;
        break;
      }
      const std::string name(Trim(body.substr(0, key_end)));
      body.remove_prefix(key_end + kKeyClose.size());
      if (name.empty() || !consume(kValueOpen)) {
        valid = false;
        break;
      }
      const auto close = body.find(kValueClose);
      if (close == std::string_view::npos) {
        if (partial && !open_value)
          open_value = ScannedToolArgument{
              .name = name,
              .value = std::string(BeforePartialDelimiter(body, kValueClose)),
              .is_string = true,
          };
        valid = false;
        // Never recover a nested example from inside an unfinished value.
        cursor = text.size();
        break;
      }
      auto argument = Argument(name, body.substr(0, close));
      body.remove_prefix(close + kValueClose.size());
      // Models sometimes repeat an argument. An identical copy is harmless;
      // conflicting copies leave no safe choice.
      const auto previous = std::ranges::find(
          call.arguments, argument.name,
          [](const auto& member) { return member.name; });
      if (previous == call.arguments.end())
        call.arguments.push_back(std::move(argument));
      else if (previous->value != argument.value ||
               previous->is_string != argument.is_string) {
        valid = false;
        break;
      }
    }
    if (valid && consume(kToolCallEnd)) {
      call.valid = true;
      call.complete = true;
      calls->push_back(std::move(call));
      cursor = static_cast<std::size_t>(body.data() - text.data());
      if (spans)
        spans->emplace_back(marker_begin, cursor);
      continue;
    }
    if (!partial)
      continue;
    // An unfinished frame streams as the arguments whose frames ended, plus
    // the open value; everything past it stays hidden until it resolves.
    call.unfinished = std::move(open_value);
    calls->push_back(std::move(call));
    break;
  }
}

void RegisterToolDialect() {
  ext::RegisterToolDialect({
      // The calls ride the native frame; the pinned chat template supplies
      // the framing, so no grammar replaces the JSON fall-through.
      .format = sampling::JsonConstraint::ToolFormat::kLing3,
      .markers = {kToolCallStart},
      // The call frame is stripped with its span, so nothing echoes behind
      // an accepted call.
      .closers = {},
      .scan_tool_calls = &ScanLing3ToolCalls,
  });
}

}  // namespace gufo::models::ling3_0
