"""Week 5 Mini Project: compare four prompting strategies."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import statistics
import time
from pathlib import Path
from typing import Any

from openai import AsyncOpenAI


MODEL = "gpt-4o-mini"
JUDGE_MODEL = "gpt-4o"
TEMPERATURE = 0.0
RATES = {
    "gpt-4o-mini": {"input": 0.15 / 1_000_000, "output": 0.60 / 1_000_000},
    "gpt-4o": {"input": 2.50 / 1_000_000, "output": 10.00 / 1_000_000},
}
BASE_DIR = (
    Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
)
DATA_DIR = BASE_DIR / "data"
FIELDS = ("company", "role", "years_experience_required")


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    records = []
    with path.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path.name}:{line_number}: invalid JSON") from exc
    return records


def prompt_zero_shot(snippet_text: str) -> list[dict[str, str]]:
    """Minimal prompt: the baseline deliberately supplies no examples."""
    return [
        {
            "role": "user",
            "content": (
                "Extract the company, job role, and minimum years of experience "
                f"from this posting as JSON: {snippet_text}"
            ),
        }
    ]


def prompt_few_shot(snippet_text: str) -> list[dict[str, str]]:
    """Use examples to demonstrate field names, ranges, and missing values."""
    return [
        {
            "role": "user",
            "content": f"""Extract exactly three fields from the job posting.

Examples:
Posting: Nimbus Labs seeks a Backend Engineer with 4+ years of API experience.
JSON: {{"company":"Nimbus Labs","role":"Backend Engineer","years_experience_required":4}}

Posting: Cedar Works is hiring a Designer. No minimum experience is stated.
JSON: {{"company":"Cedar Works","role":"Designer","years_experience_required":null}}

Rules:
- For a range, return the lower bound.
- For "7+ years", return 7.
- "Fresh graduates welcome" or no experience required means 0.
- If no experience requirement is stated, return null. Do not guess.
- Return only a JSON object with the exact fields company, role,
  and years_experience_required.

Posting: {snippet_text}
JSON:""",
        }
    ]


def prompt_structured(snippet_text: str) -> list[dict[str, str]]:
    """Constrain the task with a role, schema, and explicit edge-case rules."""
    return [
        {
            "role": "system",
            "content": """You are an expert recruitment-data extraction specialist.
Extract only facts explicitly stated in the posting. Return valid JSON and
nothing else, using exactly this schema:
{
  "company": "string or null",
  "role": "string or null",
  "years_experience_required": "integer or null"
}
Return the lower bound of ranges. Convert written numbers and X+ to an
integer. Interpret fresh-graduate or no-prior-experience language as 0.
If the years requirement is absent, return null; never infer it from a
degree, seniority label, or typical industry expectations.""",
        },
        {
            "role": "user",
            "content": f"Job posting:\n{snippet_text}",
        },
    ]


def prompt_cot(snippet_text: str) -> list[dict[str, str]]:
    """Ask for a brief decision trace followed by machine-readable output."""
    return [
        {
            "role": "user",
            "content": f"""Analyse this posting step by step:
1. Identify the hiring organisation.
2. Identify the advertised role.
3. Locate the minimum experience requirement; use 0 for fresh graduates,
   the lower bound for ranges, and null when no years are stated.

After the analysis, return a final line containing only this JSON object:
{{"company":"...","role":"...","years_experience_required":0}}

Do not expose any private chain of thought; provide a concise rationale
consisting only of the evidence for each field.

Posting: {snippet_text}""",
        }
    ]


STRATEGIES = {
    "zero_shot": prompt_zero_shot,
    "few_shot": prompt_few_shot,
    "structured": prompt_structured,
    "cot": prompt_cot,
}


def parse_response(text: str) -> dict[str, Any] | None:
    """Extract and parse the first valid JSON object from a model response."""
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)

    for match in re.finditer(r"\{", cleaned):
        try:
            value, _ = json.JSONDecoder().raw_decode(cleaned[match.start() :])
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return value
    return None


def normalise_years(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return int(value)

    text = str(value).strip().lower()
    if text in {"null", "none", "not stated", "unspecified", "unknown", "n/a"}:
        return None

    words = {
        "zero": 0,
        "one": 1,
        "two": 2,
        "three": 3,
        "four": 4,
        "five": 5,
        "six": 6,
        "seven": 7,
        "eight": 8,
        "nine": 9,
        "ten": 10,
    }
    numbers = [int(number) for number in re.findall(r"\d+", text)]
    if numbers:
        return min(numbers)
    for word, number in words.items():
        if re.search(rf"\b{word}\b", text):
            return number
    return None


def normalise_extraction(value: dict[str, Any] | None) -> dict[str, Any] | None:
    if value is None:
        return None
    aliases = {
        "company": ("company", "company_name", "organisation", "organization"),
        "role": ("role", "job_role", "job_title", "title"),
        "years_experience_required": (
            "years_experience_required",
            "years_required",
            "minimum_years_experience",
            "experience_years",
            "years",
        ),
    }
    extraction: dict[str, Any] = {}
    for canonical, candidates in aliases.items():
        extraction[canonical] = next(
            (value[key] for key in candidates if key in value), None
        )
    extraction["years_experience_required"] = normalise_years(
        extraction["years_experience_required"]
    )
    return extraction


def normalise_string(value: Any) -> str:
    if value is None:
        return ""
    return re.sub(r"[^a-z0-9]+", " ", str(value).casefold()).strip()


def score_accuracy(extracted: dict[str, Any] | None, gold: dict[str, Any]) -> int:
    """Return the number of matching fields, from 0 through 3."""
    if extracted is None:
        return 0
    score = sum(
        normalise_string(extracted.get(field)) == normalise_string(gold.get(field))
        for field in ("company", "role")
    )
    score += normalise_years(extracted.get("years_experience_required")) == (
        normalise_years(gold.get("years_experience_required"))
    )
    return int(score)


def heuristic_extract(snippet: str) -> dict[str, Any]:
    """Small transparent stand-in used only when OPENAI_API_KEY is absent."""
    company_patterns = (
        r"^(.+?) is hiring",
        r"^(.+?) seeks ",
        r"^Join (.+?) as ",
        r"^(.*?) is looking for ",
        r"^(.+?) has an opening",
        r"(?:^|\.\s*)([^.]+?) is growing",
        r"^([^:]+):",
        r"\bat (.+?)\.",
    )
    role_patterns = (
        r"is hiring a (.+?) to ",
        r"looking for a (.+?) at ",
        r"is looking for a (.+?)\.",
        r"seeks a (.+?)\.",
        r" as a (.+?)\.",
        r"opening for a (.+?)\.",
        r"[Tt]he role is (.+?)\.",
        r"^(.+?) at [^.]+\.",
        r"^[^:]+: (.+?) \(",
        r"[Rr]ole: (.+?)\.",
    )

    company = None
    for pattern in company_patterns:
        match = re.search(pattern, snippet)
        if match and match.group(1).strip():
            company = match.group(1).strip()
            break

    role = None
    for pattern in role_patterns:
        match = re.search(pattern, snippet)
        if match and match.group(1).strip():
            role = match.group(1).strip()
            break

    years = None
    if re.search(r"fresh grads|no prior experience|required\. we care", snippet, re.I):
        years = 0
    else:
        range_match = re.search(
            r"(zero|one|two|three|four|five|six|seven|eight|nine|ten|\d+)"
            r"\s+(?:to|through|-)\s+"
            r"(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|\d+)"
            r"\s+years?",
            snippet,
            re.I,
        )
        years_match = re.search(
            r"(zero|one|two|three|four|five|six|seven|eight|nine|ten|\d+)"
            r"(?:\+)?\s+years?",
            snippet,
            re.I,
        )
        match = range_match or years_match
        years = normalise_years(match.group(1)) if match else None

    return {
        "company": company,
        "role": role,
        "years_experience_required": years,
    }


def offline_response(strategy_name: str, snippet: dict[str, Any]) -> str:
    """Generate predictable test-double responses; not a substitute for LLM data."""
    extraction = heuristic_extract(snippet["snippet"])
    if strategy_name == "zero_shot":
        value = {
            "company": extraction["company"],
            "job_role": extraction["role"],
            "years_required": extraction["years_experience_required"],
        }
        if snippet["id"] == "j10":
            value["years_required"] = 5
        if snippet["id"] == "j05":
            return (
                "Company: Hooli; Role: Junior Frontend Developer; "
                "minimum years: 0"
            )
        return json.dumps(value)

    if strategy_name == "few_shot":
        if snippet["id"] == "j10":
            extraction["years_experience_required"] = None
        return json.dumps(extraction)

    if strategy_name == "structured":
        return json.dumps(extraction)

    if snippet["id"] == "j04":
        return (
            "Evidence: organisation and role are explicit, but years are "
            'approximate. Final: {"company":"Initech","role":"Lead DevOps '
            'Engineer","years_experience_required":6 trailing'
        )
    if snippet["id"] in {"j09", "j10"}:
        extraction["years_experience_required"] = (
            5 if snippet["id"] == "j09" else 5
        )
    return (
        "Evidence: the organisation and role are named directly; the minimum "
        f"is taken from the years phrase.\nFinal: {json.dumps(extraction)}"
    )


async def call_chat_model(
    client: AsyncOpenAI,
    model: str,
    messages: list[dict[str, str]],
) -> tuple[str, int, int]:
    response = await client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=TEMPERATURE,
    )
    text = response.choices[0].message.content or ""
    usage = response.usage
    input_tokens = usage.prompt_tokens if usage else 0
    output_tokens = usage.completion_tokens if usage else 0
    return text, input_tokens, output_tokens


def response_cost(model: str, input_tokens: int, output_tokens: int) -> float:
    rate = RATES[model]
    return input_tokens * rate["input"] + output_tokens * rate["output"]


async def run_one(
    strategy_name: str,
    snippet: dict[str, Any],
    mode: str,
    client: AsyncOpenAI | None,
) -> dict[str, Any]:
    start = time.perf_counter()
    messages = STRATEGIES[strategy_name](snippet["snippet"])
    if mode == "openai":
        if client is None:
            raise RuntimeError("OpenAI client is required in openai mode")
        raw_response, input_tokens, output_tokens = await call_chat_model(
            client, MODEL, messages
        )
        cost = response_cost(MODEL, input_tokens, output_tokens)
    else:
        raw_response = offline_response(strategy_name, snippet)
        input_tokens = 0
        output_tokens = 0
        cost = 0.0
    latency = time.perf_counter() - start
    parsed = parse_response(raw_response)
    return {
        "strategy": strategy_name,
        "snippet_id": snippet["id"],
        "raw_response": raw_response,
        "parsed_extraction": normalise_extraction(parsed),
        "parse_success": parsed is not None,
        "extraction_cost_usd": cost,
        "extraction_latency_s": latency,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "mode": mode,
    }


def judge_messages(
    snippet_text: str,
    extracted: dict[str, Any] | None,
    gold: dict[str, Any],
) -> list[dict[str, str]]:
    return [
        {
            "role": "system",
            "content": """You judge structured information extraction.
Score 1-4 using this rubric:
4 = all three fields correct;
3 = two correct and no fabricated data;
2 = only one correct, or a missing field was fabricated;
1 = none correct or the output is unparsable.
Return only JSON: {"score": integer, "rationale": "brief explanation"}.""",
        },
        {
            "role": "user",
            "content": json.dumps(
                {
                    "snippet": snippet_text,
                    "candidate": extracted,
                    "gold": {field: gold[field] for field in FIELDS},
                },
                ensure_ascii=False,
            ),
        },
    ]


def offline_judge_score(
    parsed: dict[str, Any] | None,
    gold: dict[str, Any],
) -> tuple[int, str]:
    correct = score_accuracy(parsed, gold)
    if parsed is None:
        return 1, "The candidate could not be parsed as JSON."
    if correct == 3:
        return 4, "All three fields match the reference."
    years_gold = gold["years_experience_required"]
    years_candidate = parsed.get("years_experience_required")
    fabricated_null = years_gold is None and years_candidate is not None
    if correct == 2 and not fabricated_null:
        return 3, "Two fields match and the missing value was not invented."
    if correct >= 1:
        return 2, "A field is incorrect or missing data was fabricated."
    return 1, "No fields match the reference."


async def score_judge(
    record: dict[str, Any],
    snippet_by_id: dict[str, dict[str, Any]],
    gold_by_id: dict[str, dict[str, Any]],
    mode: str,
    client: AsyncOpenAI | None,
) -> dict[str, Any]:
    snippet_id = record["snippet_id"]
    start = time.perf_counter()
    if mode == "openai":
        if client is None:
            raise RuntimeError("OpenAI client is required in openai mode")
        raw_judge, input_tokens, output_tokens = await call_chat_model(
            client,
            JUDGE_MODEL,
            judge_messages(
                snippet_by_id[snippet_id]["snippet"],
                record["parsed_extraction"],
                gold_by_id[snippet_id],
            ),
        )
        payload = parse_response(raw_judge)
        if not payload or not isinstance(payload.get("score"), int):
            raise ValueError(
                f"Judge returned invalid output for {record['strategy']}/{snippet_id}"
            )
        judge_score = payload["score"]
        if judge_score not in {1, 2, 3, 4}:
            raise ValueError(f"Judge score is outside 1-4 for {snippet_id}")
        rationale = str(payload.get("rationale", ""))
        judge_cost = response_cost(JUDGE_MODEL, input_tokens, output_tokens)
    else:
        raw_judge = ""
        input_tokens = 0
        output_tokens = 0
        judge_score, rationale = offline_judge_score(
            record["parsed_extraction"], gold_by_id[snippet_id]
        )
        judge_cost = 0.0
    record = dict(record)
    record.update(
        {
            "accuracy": score_accuracy(
                record["parsed_extraction"], gold_by_id[snippet_id]
            ),
            "llm_judge_score": judge_score,
            "judge_rationale": rationale,
            "judge_raw_response": raw_judge,
            "judge_cost_usd": judge_cost,
            "judge_latency_s": time.perf_counter() - start,
            "judge_input_tokens": input_tokens,
            "judge_output_tokens": output_tokens,
        }
    )
    record["cost_usd"] = (
        record["extraction_cost_usd"] + record["judge_cost_usd"]
    )
    record["latency_s"] = (
        record["extraction_latency_s"] + record["judge_latency_s"]
    )
    return record


def build_summary(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for strategy in STRATEGIES:
        group = [record for record in records if record["strategy"] == strategy]
        rows.append(
            {
                "strategy": strategy,
                "calls": len(group),
                "accuracy_mean": statistics.fmean(
                    record["accuracy"] for record in group
                ),
                "parse_rate": statistics.fmean(
                    float(record["parse_success"]) for record in group
                ),
                "judge_mean": statistics.fmean(
                    record["llm_judge_score"] for record in group
                ),
                "cost_usd": sum(record["cost_usd"] for record in group),
                "latency_p50_s": statistics.median(
                    record["latency_s"] for record in group
                ),
            }
        )
    return rows


def comparison_markdown(
    summary: list[dict[str, Any]], mode: str, records: list[dict[str, Any]]
) -> str:
    lines = [
        "# MP1 strategy comparison",
        "",
        f"Run mode: **{mode}**. "
        + (
            "Values below are deterministic offline verification metrics, not live "
            "OpenAI performance."
            if mode == "offline"
            else "Values below are from live OpenAI API calls."
        ),
        "",
        "| Strategy | Calls | Accuracy (mean of 3) | Parse rate | Judge score "
        "(1-4) | Total cost (USD) | Latency p50 (s) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary:
        lines.append(
            f"| {row['strategy']} | {row['calls']} | "
            f"{row['accuracy_mean']:.3f} | {row['parse_rate']:.1%} | "
            f"{row['judge_mean']:.2f} | ${row['cost_usd']:.6f} | "
            f"{row['latency_p50_s']:.6f} |"
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- Accuracy is the average number of correct fields out of three.",
            "- Parse rate measures whether a JSON object could be extracted.",
            "- Judge score uses the gpt-4o 1-4 rubric in OpenAI mode. In offline "
            "mode it is a transparent deterministic test double.",
            "- Cost includes extraction plus judge calls. Offline mode has no API "
            "cost; local latency must not be compared with network latency.",
            "",
            "## J10 null-value check",
            "",
        ]
    )
    for strategy in STRATEGIES:
        row = next(
            record
            for record in records
            if record["strategy"] == strategy and record["snippet_id"] == "j10"
        )
        years = (
            row["parsed_extraction"].get("years_experience_required")
            if row["parsed_extraction"]
            else "unparseable"
        )
        display_years = "null" if years is None else years
        lines.append(
            f"- `{strategy}` returned `{display_years}` for J10; "
            "the correct value is `null`."
        )
    return "\n".join(lines) + "\n"


async def run_experiment(
    mode: str = "auto",
    output_dir: Path | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    snippets = load_jsonl(DATA_DIR / "job_snippets.jsonl")
    golden_records = load_jsonl(DATA_DIR / "golden_set.jsonl")
    if len(snippets) != 10 or len(golden_records) != 10:
        raise ValueError("The experiment requires 10 snippets and 10 golden rows")

    gold_by_id = {record["id"]: record for record in golden_records}
    snippet_by_id = {record["id"]: record for record in snippets}
    if set(gold_by_id) != set(snippet_by_id):
        raise ValueError("Snippet and golden identifiers do not match")

    has_key = bool(os.environ.get("OPENAI_API_KEY"))
    if mode == "auto":
        mode = "openai" if has_key else "offline"
    if mode == "openai" and not has_key:
        raise RuntimeError(
            "OPENAI_API_KEY is required for --mode openai; use --mode offline "
            "for local verification."
        )
    if mode not in {"openai", "offline"}:
        raise ValueError(f"Unsupported mode: {mode}")

    client = AsyncOpenAI(max_retries=1) if mode == "openai" else None
    print(
        f"Running {len(snippets) * len(STRATEGIES)} extraction calls in "
        f"{mode} mode..."
    )
    extraction_records = await asyncio.gather(
        *[
            run_one(strategy_name, snippet, mode, client)
            for strategy_name in STRATEGIES
            for snippet in snippets
        ]
    )
    print("Running 40 judge evaluations...")
    scored_records = await asyncio.gather(
        *[
            score_judge(
                record, snippet_by_id, gold_by_id, mode, client
            )
            for record in extraction_records
        ]
    )
    summary = build_summary(scored_records)

    target = output_dir or BASE_DIR
    target.mkdir(parents=True, exist_ok=True)
    with (target / "run_results.jsonl").open("w", encoding="utf-8") as output:
        for record in scored_records:
            output.write(json.dumps(record, ensure_ascii=False) + "\n")
    (target / "mp1_comparison.md").write_text(
        comparison_markdown(summary, mode, scored_records), encoding="utf-8"
    )
    print(f"Completed 40/40 extraction calls and 40/40 judge evaluations ({mode}).")
    return scored_records, summary


def print_summary(summary: list[dict[str, Any]]) -> None:
    print(
        "\nStrategy     Calls  Accuracy /3  Parse  Judge /4  Cost USD     Latency p50 s"
    )
    print("-" * 79)
    for row in summary:
        print(
            f"{row['strategy']:<12} {row['calls']:>5}  "
            f"{row['accuracy_mean']:>11.3f}  {row['parse_rate']:>5.1%}  "
            f"{row['judge_mean']:>8.2f}  ${row['cost_usd']:>9.6f}  "
            f"{row['latency_p50_s']:>13.6f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=("auto", "openai", "offline"),
        default="auto",
        help="auto uses live OpenAI when a key exists, otherwise offline.",
    )
    args = parser.parse_args()
    _, summary = asyncio.run(run_experiment(args.mode))
    print_summary(summary)


if __name__ == "__main__":
    main()
