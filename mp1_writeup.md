# Prompt Lab reflection

## 1. Which strategy won?

In the live run (gpt-4o-mini, temperature 0.0, judged by gpt-4o), **few-shot,
structured and chain-of-thought tied on quality**: each averaged 3.000 of 3
correct fields, parsed 100% of the time, and scored 4.00 on the four-point judge
rubric. Zero-shot was clearly last on quality at 2.200 accuracy and 2.60 judge,
even though it also parsed 100%, so its loss was in field content, not output
format. Cost and latency barely separated the strategies: total cost ran from
$0.0109 (few-shot) to $0.0120 (zero-shot) and p50 latency from 2.97 s
(structured) to 3.38 s (chain-of-thought), and both include the judge calls.
Because quality is tied, I would break the tie on the output contract:
structured had the second-lowest cost, the fastest p50, and an explicit schema
and persona that do not depend on examples staying current.

## 2. What was surprising?

The most important edge case was **J10**. The posting deliberately states no
specific years requirement, so `null` is correct, and a weak prompt can turn
"PhD preferred" or "demonstrated impact" into a guessed number. I expected
zero-shot to fail here, but in the live run **all four strategies returned
`null`**, so gpt-4o-mini did not take the bait. The gap was elsewhere:
zero-shot dropped to 2.200 accuracy with no parsing failures, which shows that
a response can be valid JSON and still be wrong. The structured prompt's
explicit "do not infer" rule and schema remain cheap insurance against the J10
failure mode, but this run does not show that they were needed. Chain-of-thought
also matched the best strategies despite its extra reasoning text, because the
parser locates the final JSON object inside the prose.

## 3. What would I use for my capstone?

For my RAG capstone, I would start with the **structured strategy** whenever
the output feeds another system: metadata extraction, citation records, or
evidence classification. It states the allowed schema, distinguishes `null`
from zero, and makes unsupported inference explicitly unacceptable. I would
reserve CoT for a separate human-review explanation or a critic pass, not for
the primary JSON payload.

## 4. What would I try next?

Given another day, I would first rerun the live experiment several times at
temperature 0 and report the spread, because my two live runs already differed
slightly (zero-shot judge score 2.50 in one and 2.60 in the other). I would
also report p50/p95 latency, then add 20-30 domain-specific edge cases, since
ten snippets are too few to separate three tied strategies. After that I would
calibrate the judge against a human-scored subset and test pairwise judging to
expose disagreement that a single 1-4 score hides.
