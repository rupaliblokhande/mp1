# MP1 strategy comparison

Run mode: **offline**. Values below are deterministic offline verification metrics, not live OpenAI performance.

| Strategy | Calls | Accuracy (mean of 3) | Parse rate | Judge score (1-4) | Total cost (USD) | Latency p50 (s) |
|---|---:|---:|---:|---:|---:|---:|
| zero_shot | 10 | 2.600 | 90.0% | 3.50 | $0.000000 | 0.000167 |
| few_shot | 10 | 3.000 | 100.0% | 4.00 | $0.000000 | 0.000079 |
| structured | 10 | 3.000 | 100.0% | 4.00 | $0.000000 | 0.000067 |
| cot | 10 | 2.500 | 90.0% | 3.40 | $0.000000 | 0.000068 |

## Interpretation

- Accuracy is the average number of correct fields out of three.
- Parse rate measures whether a JSON object could be extracted.
- Judge score uses the gpt-4o 1-4 rubric in OpenAI mode. In offline mode it is a transparent deterministic test double.
- Cost includes extraction plus judge calls. Offline mode has no API cost; local latency must not be compared with network latency.

## J10 null-value check

- `zero_shot` returned `5` for J10; the correct value is `null`.
- `few_shot` returned `null` for J10; the correct value is `null`.
- `structured` returned `null` for J10; the correct value is `null`.
- `cot` returned `5` for J10; the correct value is `null`.
