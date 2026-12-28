# MP1 strategy comparison

Run mode: **openai**. Values below are from live OpenAI API calls.

| Strategy | Calls | Accuracy (mean of 3) | Parse rate | Judge score (1-4) | Total cost (USD) | Latency p50 (s) |
|---|---:|---:|---:|---:|---:|---:|
| zero_shot | 10 | 2.200 | 100.0% | 2.60 | $0.011983 | 3.370454 |
| few_shot | 10 | 3.000 | 100.0% | 4.00 | $0.010854 | 3.085392 |
| structured | 10 | 3.000 | 100.0% | 4.00 | $0.010909 | 2.974485 |
| cot | 10 | 3.000 | 100.0% | 4.00 | $0.011102 | 3.382644 |

## Interpretation

- Accuracy is the average number of correct fields out of three.
- Parse rate measures whether a JSON object could be extracted.
- Judge score uses the gpt-4o 1-4 rubric in OpenAI mode. In offline mode it is a transparent deterministic test double.
- Cost includes extraction plus judge calls. Offline mode has no API cost; local latency must not be compared with network latency.

## J10 null-value check

- `zero_shot` returned `null` for J10; the correct value is `null`.
- `few_shot` returned `null` for J10; the correct value is `null`.
- `structured` returned `null` for J10; the correct value is `null`.
- `cot` returned `null` for J10; the correct value is `null`.
