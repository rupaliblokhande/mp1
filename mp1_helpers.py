"""Reusable helpers for the Week 5 prompt-evaluation project."""

from __future__ import annotations

import json
import re
import statistics
from pathlib import Path
from typing import Any, Mapping

from openai import AsyncOpenAI


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    """Load JSON objects from a JSON Lines file.

    Args:
        path: Path to the JSONL input file.

    Returns:
        A list containing one dictionary for each non-empty line.

    Raises:
        ValueError: If a line contains invalid JSON. The message identifies the
            source file and line number.
    """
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


def parse_response(text: str) -> dict[str, Any] | None:
    """Extract the first valid JSON object from a model response.

    Markdown fences and ordinary prose before the JSON object are tolerated.
    This is particularly useful for chain-of-thought responses that include
    a short rationale before the final machine-readable output.

    Returns:
        The decoded dictionary, or ``None`` when no JSON object can be parsed.
    """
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
    """Normalise an experience requirement to its minimum number of years.

    Numeric values, written numbers, ranges, and values such as ``"5+"`` are
    supported. Explicitly absent values such as ``None`` or ``"not stated"``
    remain ``None``.
    """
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
    """Convert a parsed response to the canonical extraction schema.

    Common alternatives such as ``company_name``, ``job_role``, and
    ``years_required`` are mapped to the three golden-set field names.

    Returns:
        A canonical extraction dictionary, or ``None`` when parsing failed.
    """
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
    # Models invent years keys such as "minimum_years_of_experience"; fall
    # back to any key naming years rather than silently dropping the value.
    if not any(key in value for key in aliases["years_experience_required"]):
        extraction["years_experience_required"] = next(
            (value[key] for key in value if "year" in key.lower()), None
        )
    extraction["years_experience_required"] = normalise_years(
        extraction["years_experience_required"]
    )
    return extraction


def normalise_string(value: Any) -> str:
    """Normalise text for deterministic extraction scoring.

    Values are lower-cased, punctuation is replaced with spaces, and repeated
    whitespace is removed so harmless formatting differences do not reduce the
    accuracy score.
    """
    if value is None:
        return ""
    return re.sub(r"[^a-z0-9]+", " ", str(value).casefold()).strip()


def score_accuracy(extracted: dict[str, Any] | None, gold: dict[str, Any]) -> int:
    """Score an extraction against one golden-set record.

    Returns:
        The number of matching fields out of company, role, and required years.
        The possible values are 0, 1, 2, and 3.
    """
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
    """Extract fields from the ten supplied snippets without an API call.

    This deterministic rule-based adapter is only for verifying the local
    pipeline, parser, and metrics. It is not intended as a substitute for the
    live LLM experiment. It is only used for offline_response testing.
    """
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
    """Create a predictable strategy-specific response for offline testing.

    The responses intentionally include realistic differences such as field
    aliases, prose around JSON, malformed input, and the J10 null-value trap.
    They allow all 40 experiment records to run without making paid API calls.
    """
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
        extraction["years_experience_required"] = 5
    return (
        "Evidence: the organisation and role are named directly; the minimum "
        f"is taken from the years phrase.\nFinal: {json.dumps(extraction)}"
    )


async def call_chat_model(
    client: AsyncOpenAI,
    model: str,
    messages: list[dict[str, str]],
    temperature: float,
) -> tuple[str, int, int]:
    """Send one asynchronous chat-completion request.

    Args:
        client: Configured asynchronous OpenAI client.
        model: OpenAI model name.
        messages: Chat messages to send to the model.
        temperature: Sampling temperature used for the request.

    Returns:
        A tuple containing response text, input-token count, and output-token
        count.
    """
    response = await client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=temperature,
    )
    text = response.choices[0].message.content or ""
    usage = response.usage
    input_tokens = usage.prompt_tokens if usage else 0
    output_tokens = usage.completion_tokens if usage else 0
    return text, input_tokens, output_tokens


def response_cost(
    model: str,
    input_tokens: int,
    output_tokens: int,
    rates: Mapping[str, Mapping[str, float]],
) -> float:
    """Calculate the estimated USD cost of one model response.

    Input and output tokens are priced separately because the project records
    each rate explicitly in the model-rate table.
    """
    rate = rates[model]
    return input_tokens * rate["input"] + output_tokens * rate["output"]


def judge_messages(
    snippet_text: str,
    extracted: dict[str, Any] | None,
    gold: dict[str, Any],
    fields: tuple[str, ...],
) -> list[dict[str, str]]:
    """Build the messages used by the LLM-as-Judge evaluation.

    The judge receives the original posting, candidate extraction, reference
    extraction, and the required 1-4 scoring rubric. It is instructed to return
    a JSON object containing a score, fabrication flag, and rationale.
    """
    return [
        {
            "role": "system",
            "content": """You judge structured information extraction.
Score 1-4 using this exact rubric:
4 = all three fields are correct and no unsupported information exists.
3 = two fields are correct; the remaining field is missing or incorrect,
    and the response does not fabricate information.
2 = one field is correct, or unsupported information was added.
1 = no fields are correct, the response is unparsable, or hallucination
    materially changes the extraction.

If the reference years_experience_required value is null and the candidate
supplies a number or other invented value, set fabricated_information=true
and assign a score no higher than 2.

Return only JSON with this exact shape:
{"score": integer, "fabricated_information": boolean, "rationale": "brief explanation"}.""",
        },
        {
            "role": "user",
            "content": json.dumps(
                {
                    "snippet": snippet_text,
                    "candidate": extracted,
                    "gold": {field: gold[field] for field in fields},
                },
                ensure_ascii=False,
            ),
        },
    ]


def offline_judge_score(
    parsed: dict[str, Any] | None,
    gold: dict[str, Any],
) -> tuple[int, bool, str]:
    """Apply the project judge rubric without an LLM call.

    This deterministic judge keeps offline runs testable while mirroring the
    1-4 scoring policy used by the live gpt-4o judge.

    Returns:
        A tuple containing the integer score, fabrication flag, and explanation.
    """
    correct = score_accuracy(parsed, gold)
    if parsed is None:
        return 1, False, "The candidate could not be parsed as JSON."
    fabricated_information = (
        gold["years_experience_required"] is None
        and parsed.get("years_experience_required") is not None
    )
    if correct == 3:
        return 4, False, "All three fields match the reference."
    if correct == 2 and not fabricated_information:
        return (
            3,
            False,
            "Two fields match and the missing value was not invented.",
        )
    if correct >= 1:
        return (
            2,
            fabricated_information,
            "A field is incorrect or missing data was fabricated.",
        )
    return 1, fabricated_information, "No fields match the reference."


def build_summary(
    records: list[dict[str, Any]], strategies: Mapping[str, Any]
) -> list[dict[str, Any]]:
    """Aggregate per-call metrics into one summary row per strategy.

    The summary includes mean field accuracy, JSON parse rate, mean judge score,
    total cost, and median end-to-end latency.
    """
    rows = []
    for strategy in strategies:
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
    summary: list[dict[str, Any]],
    mode: str,
    records: list[dict[str, Any]],
    strategies: Mapping[str, Any],
) -> str:
    """Generate the Markdown comparison report.

    The report contains the strategy metrics, metric definitions, and a
    strategy-by-strategy check that J10's years field is ``null`` rather than a
    fabricated requirement.
    """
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
    for strategy in strategies:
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


def per_snippet_markdown(
    records: list[dict[str, Any]],
    gold_by_id: Mapping[str, Mapping[str, Any]],
    strategies: Mapping[str, Any],
) -> str:
    """Build a per-snippet table of what each strategy returned.

    Every snippet gets one reference row from the golden set followed by one
    row per strategy, with separate Company, Role, and Years of experience
    columns. Each strategy row also shows the LLM-judge score out of four (the
    1-4 rubric), marks answers the judge flagged as fabricated, and shows the
    field accuracy out of three. Unparseable responses show ``unparseable``.

    Returns:
        A Markdown table with one row per snippet and source.
    """

    def text(value: Any) -> str:
        return ("null" if value is None else str(value)).replace("|", "\\|")

    header = [
        "Snippet",
        "Source",
        "Company",
        "Role",
        "Years of experience",
        "Judge score (1-4)",
        "Accuracy (0-3)",
    ]
    lines = [
        "| " + " | ".join(header) + " |",
        "|---|---|---|---|---:|---:|---:|",
    ]
    by_key = {(r["snippet_id"], r["strategy"]): r for r in records}
    for snippet_id in sorted(gold_by_id):
        gold = gold_by_id[snippet_id]
        lines.append(
            "| "
            + " | ".join(
                [
                    snippet_id.upper(),
                    "**golden**",
                    text(gold["company"]),
                    text(gold["role"]),
                    text(gold["years_experience_required"]),
                    "",
                    "",
                ]
            )
            + " |"
        )
        for strategy in strategies:
            record = by_key[(snippet_id, strategy)]
            extraction = record["parsed_extraction"]
            if extraction is None:
                fields = ["unparseable", "unparseable", "unparseable"]
            else:
                fields = [
                    text(extraction.get("company")),
                    text(extraction.get("role")),
                    text(extraction.get("years_experience_required")),
                ]
            flag = " (fabricated)" if record["fabricated_information"] else ""
            lines.append(
                "| "
                + " | ".join(
                    [
                        "",
                        strategy,
                        *fields,
                        f"{record['llm_judge_score']}/4{flag}",
                        f"{record['accuracy']}/3",
                    ]
                )
                + " |"
            )
    return "\n".join(lines) + "\n"
