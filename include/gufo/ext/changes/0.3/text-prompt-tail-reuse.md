# Text runner prompt-tail checkpoint reuse

Text (`src/ext/text.hpp`): `TextRunnerCapabilities::prompt_tail_reuse`
(default false) declares that a runner may stop prefill passes at its own
unaligned prompt boundaries: it keeps checkpoints at its complete prompt and
stable prompt boundary at their exact positions outside
`prefill_alignment`, ending a pass at the stable boundary and resuming it, so
every such stored state ends a pass the runner itself took while every other
pass boundary stays aligned. With it, the text cache also restores such an
unaligned checkpoint for a longer prompt, like a runner with alignment 1:
exact text follows, not bit-identical arithmetic. Without it, only an
unchanged retry restores a complete-prompt checkpoint below the prompt end,
and stable boundaries round down to the alignment. Source compatible;
extensions that construct `TextRunnerCapabilities` with designated
initializers rebuild.
