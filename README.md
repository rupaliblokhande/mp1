# Week 5 Graded Mini Project: Prompt Lab

This submission compares zero-shot, few-shot, structured, and
chain-of-thought prompting on the same ten job-posting extraction task.

## Files

| File | Purpose |
|---|---|
| `mp1_prompt_lab.ipynb` | Executable notebook with the complete experiment |
| `mp1_prompt_lab.py` | Runnable source version of the same implementation |
| `mp1_helpers.py` | Documented parsing, scoring, cost, and reporting helpers |
| `mp1_comparison.md` | Generated strategy comparison and J10 null-value check |
| `mp1_writeup.md` | One-page reflection and recommendation |
| `run_results.jsonl` | Per-call outputs and scores for auditability |
| `data/job_snippets.jsonl` | Ten supplied job postings |
| `data/golden_set.jsonl` | Supplied reference extractions |

## Install and run

Use Python 3.10 or newer:

```bash
cd "/mnt/c/AI/graded-projects/m1/week5-m1-lab"

python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
#Run the offline verification:
python mp1_prompt_lab.py --mode offline
#python mp1_prompt_lab.py --mode auto
To run the real OpenAI evaluation:
export OPENAI_API_KEY="your-key"
python mp1_prompt_lab.py --mode openai

To launch Jupyter:
python -m pip install jupyter
jupyter notebook mp1_prompt_lab.ipynb
#In Jupyter, choose Kernel → Restart & Run All.

```

`auto` uses live OpenAI calls when `OPENAI_API_KEY` is present. To explicitly
run the required live evaluation:

```bash
export OPENAI_API_KEY=...
python mp1_prompt_lab.py --mode openai
```

On PowerShell:

```powershell
$env:OPENAI_API_KEY = "..."
python mp1_prompt_lab.py --mode openai
```


For a dependency-light development check without an API key:

```bash
python mp1_prompt_lab.py --mode offline
```

Offline mode is a transparent deterministic test adapter. It verifies all
40 extraction tasks, the parser, scorer, comparison, and failure paths, but it
does not claim to measure live LLM quality, network latency, or API cost.

Open `mp1_prompt_lab.ipynb` and run all cells from the project folder for the
notebook version. The included notebook outputs were generated in offline
mode because no API key was available in the build environment.

## Interpreting the results

- Accuracy is the mean number of matching fields out of three.
- Parse rate is the proportion from which a JSON object was extracted.
- Judge score is from 1 to 4. Live mode uses gpt-4o as judge; offline mode
  uses a deterministic implementation of the same rubric.
- Cost includes the extraction and judge calls.
- Latency p50 is median end-to-end extraction plus judge time.
- J10 is intentionally absent a years requirement. The correct output is
  `null`, not a guessed value.

Run `--mode openai` before making production cost, latency, or prompt-quality
claims. The data and prompts are identical between modes so the results are
directly comparable after a live run.
