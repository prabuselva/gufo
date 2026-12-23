#include <stdexcept>
#include <string>
#include <string_view>

#include "src/runtime/constraint/json_constraint.hpp"

namespace gufo::sampling {
namespace {
// Fork extension: Gemma 4's native tool-call syntax defines GemmaToolSyntax()
// used by Syntax() below for ToolFormat::kGemma4 (a staged model).
#include "staging/core/json/json_constraint_gemma_syntax_staging.inl"
}  // namespace

std::string JsonConstraint::TaggedArguments::Close(std::string_view key) const {
  return value_close_prefix.empty()
             ? value_close
             : value_close_prefix + std::string(key) + value_close_suffix;
}

const JsonConstraint::ToolSyntax& JsonConstraint::Syntax(ToolFormat format) {
  // Native envelope approach: llama.cpp common/parsers/qwen3-coder.cpp at
  // 6a2743f028f78bfb88a7189607b49bde30df3769.
  static const ToolSyntax qwen{
      .open = "<tool_call>",
      .name_prefix = "\n<function=",
      .name_suffix = ">\n",
      .close = "</function>\n</tool_call>",
      .tagged =
          TaggedArguments{
              .parameter_open = "<parameter=",
              .raw_value_open = ">\n",
              .typed_value_open = ">\n",
              .value_close = "\n</parameter>\n",
          },
      .reasoning_header = true,
  };
  // Fork extension: retain the DeepSeek DSML descriptor and the staged Gemma 4
  // / Ling 3.0 dialects alongside upstream's Qwen grammar (the fork's
  // ToolFormat superset is kept for backward compatibility).
  static const ToolSyntax deepseek{
      .open = "<｜DSML｜tool_calls>",
      .name_prefix = "\n<｜DSML｜invoke name=\"",
      .name_suffix = "\">\n",
      .close = "</｜DSML｜invoke>",
      .block_close = "\n</｜DSML｜tool_calls>",
      .tagged =
          TaggedArguments{
              .parameter_open = "<｜DSML｜parameter name=\"",
              .raw_value_open = "\" string=\"true\">",
              .typed_value_open = "\" string=\"false\">",
              .value_close = "</｜DSML｜parameter>",
              .parameter_separator = "\n",
          },
      .reasoning_header = true,
  };
  if (format == ToolFormat::kQwen)
    return qwen;
  if (format == ToolFormat::kDeepSeek)
    return deepseek;
  // Gemma 4 stages a native descriptor: the marker names a function after
  // `call:` and its arguments are a complete JSON dialect with raw strings
  // and bare keys, so the schema compiles directly in that spelling.
  if (format == ToolFormat::kGemma4)
    return GemmaToolSyntax();
  // Ling 3.0 Flash writes its native `<arg_key>` calls without a grammar; the
  // HTTP layer recognizes the frames in the output instead. The reference
  // project constrains this dialect with neither form.
  if (format == ToolFormat::kLing3)
    throw std::invalid_argument(
        "Ling 3.0 Flash tool calls have no native grammar");
  throw std::invalid_argument("the JSON tool format has no native syntax");
}

}  // namespace gufo::sampling
