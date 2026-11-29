// Gemma 4 native tool-call syntax, included verbatim inside the anonymous
// namespace of src/core/json_constraint.cpp (src/json_constraint_gemma_syntax
// seam). Gemma 4 renders one call per function as
// `<|tool_call>call:NAME{...}<tool_call|>` with arguments in a complete JSON
// dialect: `<|"|>`-delimited raw strings without escapes, bare keys ending at
// ':', no insignificant whitespace and members in sorted key order. The
// staging schema compiler enforces this spelling through the shared
// ValueSyntax and ToolSyntax descriptors.

// A bare Gemma 4 key ends at its first ':' and may not hold structure bytes;
// its parser trims surrounding whitespace and reads `<|"|>` as a quoted key.
// Other names use the quoted form.
inline constexpr std::string_view kGemmaQuote = "<|\"|>";

const JsonConstraint::ToolSyntax& GemmaToolSyntax() {
  static const JsonConstraint::ToolSyntax syntax{
      .open = "<|tool_call>",
      .name_prefix = "call:",
      .close = "<tool_call|>",
      // Gemma 4 ends a function name at its first brace.
      .name_delimiters = "{",
      .values =
          JsonConstraint::ValueSyntax{
              .string_open = std::string(kGemmaQuote),
              .string_close = std::string(kGemmaQuote),
              .bare_keys = true,
              // The template renders arguments compactly.
              .whitespace = false,
              .sorted_keys = true,
          },
      // A complete `call:` header written inside reasoning ends the channel.
      .reasoning_header = true,
  };
  return syntax;
}
