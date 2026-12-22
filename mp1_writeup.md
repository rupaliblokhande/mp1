# Prompt Lab reflection

## 1. Which strategy won?

In the verified offline run, **structured / role-based and few-shot tied for
the quality lead**: both averaged 3.000 of 3 correct fields, achieved 100% JSON
parsing, and averaged 4.00 on the four-point judge rubric. I recommend
structured as the production default because its explicit schema and persona
express the output contract without relying on examples becoming stale.
Zero-shot was less consistent about field names. Chain-of-thought had lower
parsing reliability because a reasoning preamble is an extra failure surface
for an extraction consumer. These offline values verify the pipeline rather
than live model behaviour. Cost and network latency remain intentionally zero
in offline mode; they should be taken from `--mode openai` before a real
operational decision.

## 2. What was surprising?

The most important edge case was **J10**. The posting deliberately states no
specific years requirement, so `null` is correct. A weak prompt can convert a
PhD or "impact" signal into a guessed number. The structured prompt's explicit
"do not infer" instruction and schema are therefore not cosmetic: they prevent
a plausible but unsupported extraction. The offline failure tests also showed
why a parser must locate a JSON object inside CoT prose and why field aliases
and number normalisation are needed. "Three to five years" becomes 3, and
"fresh grads welcome" becomes 0. The experiment separates extraction quality
from presentation quality instead of assuming that prose reasoning means a
better machine-readable answer.

## 3. What would I use for my capstone?

For my RAG capstone, I would start with the **structured strategy** whenever
the output feeds another system: metadata extraction, citation records, or
evidence classification. It states the allowed schema, distinguishes `null`
from zero, and makes unsupported inference explicitly unacceptable. I would
reserve CoT for a separate human-review explanation or a critic pass, not for
the primary JSON payload.

## 4. What would I try next?

Given another day, I would first run the real OpenAI mode several times at
temperature 0, record token-derived cost and p50/p95 latency, and report
variation rather than one lucky run. I would then add 20-30 domain-specific
edge cases, calibrate the judge against a human-scored subset, and test
pairwise judging to expose disagreement that a single 1-4 score hides. Those
steps would turn the current end-to-end verified implementation into a
statistically stronger prompt-selection decision.
