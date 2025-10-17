# OlympiadBench Multi-Agent (LangGraph + GPT‑4o)

This repo evaluates a **LangGraph** multi‑agent system (max 5 agents, we use 4) on a 50‑problem sample from **OlympiadBench** and compares it to a **GPT‑4o zero‑shot** baseline. It also runs a **MAST‑style annotator** to tag failure modes and computes **pairwise correlations** between (i) your *manual annotations*, (ii) the *MAST LLM‑as‑a‑Judge* annotations, and (iii) **task success**.

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export OPENAI_API_KEY=sk-...

# 1) Download the test set (the exact path from your link)
python tools/download_data.py       --url https://raw.githubusercontent.com/BaohaoLiao/RSD/main/external/qwen25_math_evaluation/data/olympiadbench/test.json       --out data/test.json

# 2) Baseline (zero‑shot) on 50 sampled Qs (seed=42)
python run_eval.py --mode baseline --model gpt-4o --data data/test.json --out logs/baseline_seed42.jsonl --sample-size 50 --seed 42

# 3) Multi‑agent (LangGraph workflow) on the same split
python run_eval.py --mode mas --model gpt-4o --data data/test.json --out logs/mas_seed42.jsonl --sample-size 50 --seed 42 --max-iters 3 --num-agents 4

# 4) Automatic MAST‑style annotation using GPT‑4o (LLM‑as‑Judge)
python mast_annotator.py --logs logs/mas_seed42.jsonl --out logs/mast_tags.jsonl --model gpt-4o

# 5) Manual annotations (CSV with columns: problem_id, failure_modes(semi-colon separated), success[0/1])
#    You can start from tools/manual_annotations_template.csv
#    Fill it for 5 chosen samples.
#    (Optional) We include tools/sample_annotations.json just to show the required JSON format.

# 6) Correlation + Plots
python analyze.py       --logs logs/mas_seed42.jsonl       --mast logs/mast_tags.jsonl       --manual tools/manual_annotations_template.csv       --out analysis/report.json
```

### Agents (≤5)
1. **Planner** – route: trivial vs. decompose → solver loop.
2. **Solver** – proposes a solution; outputs final in `\boxed{}`.
3. **Critic** – checks steps, format, math plausibility; suggests fix.
4. **Arbiter** – decides to accept or request one more solver pass.
*(Optional 5th would be a Tool‑Agent; instead we expose a tiny SymPy tool callable by Solver.)*

### Logs & JSON trace format
Each problem run is logged as one JSON object with:
- `task` – the original problem text
- `trace` – a list of steps (agent, inputs, outputs, tool calls, timestamps)
- `num_agents`
- `identified_failure_modes` – filled by manual or MAST annotator
- `summary` – note on what went wrong (or why it worked)

See `tools/sample_annotations.json` for the requested schema example.
