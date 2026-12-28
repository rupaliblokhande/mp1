"""Week 5 Mini Project: compare four prompting strategies."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import time
from pathlib import Path
from typing import Any

from openai import AsyncOpenAI

from mp1_helpers import (
    build_summary,
    call_chat_model,
    comparison_markdown,
    judge_messages,
    load_jsonl,
    normalise_extraction,
    offline_judge_score,
    offline_response,
    parse_response,
    response_cost,
    score_accuracy,
)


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
            client, MODEL, messages, TEMPERATURE
        )
        cost = response_cost(MODEL, input_tokens, output_tokens, RATES)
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
                FIELDS,
            ),
            TEMPERATURE,
        )
        payload = parse_response(raw_judge)
        if (
            not payload
            or not isinstance(payload.get("score"), int)
            or not isinstance(payload.get("fabricated_information"), bool)
        ):
            raise ValueError(
                f"Judge returned invalid output for {record['strategy']}/{snippet_id}"
            )
        judge_score = payload["score"]
        if judge_score not in {1, 2, 3, 4}:
            raise ValueError(f"Judge score is outside 1-4 for {snippet_id}")
        fabricated_information = payload["fabricated_information"]
        if fabricated_information and judge_score > 2:
            raise ValueError(
                f"Judge gave a fabricated response score above 2 for {snippet_id}"
            )
        rationale = str(payload.get("rationale", ""))
        judge_cost = response_cost(
            JUDGE_MODEL, input_tokens, output_tokens, RATES
        )
    else:
        raw_judge = ""
        input_tokens = 0
        output_tokens = 0
        judge_score, fabricated_information, rationale = offline_judge_score(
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
            "fabricated_information": fabricated_information,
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
    summary = build_summary(scored_records, STRATEGIES)

    target = output_dir or BASE_DIR
    target.mkdir(parents=True, exist_ok=True)
    with (target / "run_results.jsonl").open("w", encoding="utf-8") as output:
        for record in scored_records:
            output.write(json.dumps(record, ensure_ascii=False) + "\n")
    (target / "mp1_comparison.md").write_text(
        comparison_markdown(summary, mode, scored_records, STRATEGIES),
        encoding="utf-8",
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
