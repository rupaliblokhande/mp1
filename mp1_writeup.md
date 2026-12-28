# Prompt Lab reflection

## 1. Which strategy won?

In the live run (gpt-4o-mini, temperature 0.0, judged by gpt-4o), **all four
strategies tied on quality**: each averaged 3.000 of 3 correct fields, parsed
100% of the time, and scored 4.00 on the four-point judge rubric. Only cost and
latency separated them, and only slightly. Total cost ran from $0.0106
(zero-shot) to $0.0110 (chain-of-thought), but the gpt-4o judge calls are about
97% of that; extraction alone cost $0.0003 (zero-shot) to $0.0006
(chain-of-thought), because chain-of-thought wrote the most output (593 tokens
against 207 for few-shot). Structured had the fastest p50 at 2.80 s and
chain-of-thought the slowest at 3.36 s. Because quality is tied, I would pick
**structured** on the tie-break: it was fastest and its explicit schema fixes
the key names, which zero-shot did not (see below).

## 2. What was surprising?

The most important edge case was **J10**. The posting deliberately states no
specific years requirement, so `null` is correct, and a weak prompt can turn
"PhD preferred" or "demonstrated impact" into a guessed number. I expected
zero-shot to fail here, but **all four strategies ended up with `null`** (zero-shot
wrote "not specified", which my normaliser maps to `null`), so
gpt-4o-mini did not take the bait. The bigger surprise was my own bug. My first
live run showed zero-shot at only 2.200 accuracy, but the model had answered
correctly; it just named the years field `minimum_years_of_experience` while my
normaliser only knew `minimum_years_experience`, so the value was dropped and
the judge was shown `null`. After I made the key matching tolerant, zero-shot
scored 3.000. The lesson is that without a schema, zero-shot answers vary in
their key names (it used two different spellings in one run), and that this
shows up as a scoring problem unless the parser is defensive. Chain-of-thought
matched the best strategies despite its extra reasoning text, because the
parser locates the final JSON object inside the prose.

## 3. What would I use for my capstone?

For my RAG capstone, I would start with the **structured strategy** whenever
the output feeds another system: metadata extraction, citation records, or
evidence classification. It states the allowed schema, distinguishes `null`
from zero, and makes unsupported inference explicitly unacceptable. I would
reserve CoT for a separate human-review explanation or a critic pass, not for
the primary JSON payload.

## 4. What would I try next?

Given another day, I would first add 20-30 harder and messier snippets, because
ten snippets all scored perfectly and cannot separate four tied strategies. I
would rerun the live experiment several times at temperature 0 and report the
spread, since my live runs already differed slightly in latency (zero-shot p50
was 3.37 s in one run and 3.14 s in another). I would also test enforcing the
schema with the API's JSON mode so key names cannot drift, report p50/p95
latency, calibrate the judge against a human-scored subset, and try pairwise
judging to expose disagreement that a single 1-4 score hides.
