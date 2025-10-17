#!/usr/bin/env python3
import argparse, json, re, os, textwrap
from typing import Any, Dict, List, Tuple

def load_jsonl(path: str) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f]

def parse_task_blob(task_blob: Any) -> Tuple[str, str]:
    """
    Returns (task_text, gold_raw). Handles the case where .task is a JSON string
    with keys {task, gold}, or just a plain string.
    """
    task_text, gold_raw = "", ""
    if isinstance(task_blob, dict):
        task_text = str(task_blob.get("task", ""))
        gold_raw = str(task_blob.get("gold", ""))
    elif isinstance(task_blob, str):
        s = task_blob.strip()
        try:
            d = json.loads(s)
            task_text = str(d.get("task", s))
            gold_raw  = str(d.get("gold", ""))
        except Exception:
            task_text = s
            gold_raw = ""
    else:
        task_text = str(task_blob)
        gold_raw = ""
    return task_text, gold_raw

BOXED_RE = re.compile(r"\\boxed\{([^}]*)\}")
MATH_VAL_RE = re.compile(r"\$+([^$]+)\$+")

def guess_final_answer(text: str) -> str:
    """
    Heuristic: last \boxed{...}. If none, last $...$ inline math. Otherwise empty.
    """
    if not isinstance(text, str):
        return ""
    m = None
    for m in BOXED_RE.finditer(text):
        pass
    if m:
        return m.group(1).strip()
    n = None
    for n in MATH_VAL_RE.finditer(text):
        pass
    return n.group(1).strip() if n else ""

def wrap(s: str, width: int = 100) -> str:
    return "\n".join(textwrap.wrap(s, width=width, replace_whitespace=False)) if s else ""

def truncate(s: str, max_chars: int) -> str:
    if s is None:
        return ""
    if len(s) <= max_chars:
        return s
    return s[:max_chars] + " …[truncated]"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", required=True, help="Path to MAS JSONL logs")
    ap.add_argument("--ids", required=True, help="Comma-separated problem_ids, e.g. 45,39,30,17,13")
    ap.add_argument("--out", required=True, help="Output .txt file")
    ap.add_argument("--max-chars", type=int, default=1200, help="Max chars per field when dumping")
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    ids = {int(x.strip()) for x in args.ids.split(",") if x.strip()}
    rows = load_jsonl(args.logs)

    by_id = {r.get("problem_id"): r for r in rows if "problem_id" in r}

    with open(args.out, "w", encoding="utf-8") as out:
        for pid in sorted(ids):
            rec = by_id.get(pid)
            out.write("="*80 + f"\n### Problem ID {pid}\n" + "="*80 + "\n")
            if not rec:
                out.write("Not found in logs.\n\n")
                continue

            task_text, gold_raw = parse_task_blob(rec.get("task"))
            pred_text = rec.get("pred", "")
            trace = rec.get("trace", []) or []

            out.write("\n-- Task --\n")
            out.write(wrap(truncate(task_text, args.max_chars)) + "\n\n")

            out.write("-- Gold (raw) --\n")
            out.write(wrap(truncate(str(gold_raw), args.max_chars)) + "\n\n")

            out.write("-- Pred (model final narrative) --\n")
            out.write(wrap(truncate(str(pred_text), args.max_chars)) + "\n\n")

            # final step
            if trace:
                last = trace[-1]
                out.write("-- Final Step --\n")
                out.write(f"Agent: {last.get('agent')}\n")
                if "iteration" in last:
                    out.write(f"Iteration: {last.get('iteration')}\n")
                out.write("Output:\n")
                out.write(wrap(truncate(str(last.get("output","")), args.max_chars)) + "\n\n")
            else:
                out.write("-- Final Step --\n(no trace)\n\n")

            # guesses
            final_guess = guess_final_answer(pred_text or (trace[-1].get("output","") if trace else ""))
            gold_guess  = guess_final_answer(str(gold_raw))
            out.write("-- Heuristic guesses --\n")
            out.write(f"final_answer_guess: {final_guess or '(none)'}\n")
            out.write(f"gold_guess: {gold_guess or '(none)'}\n\n")

            # compact trace
            out.write("-- Compact Trace --\n")
            for step in trace:
                agent = step.get("agent","?")
                it    = step.get("iteration")
                it_s  = f" iter={it}" if it is not None else ""
                out.write(f"[{agent}{it_s}] ")
                body = truncate(str(step.get("output","")).replace("\n"," ").strip(), 280)
                out.write(wrap(body, width=100) + "\n")
            out.write("\n")

    print(f"Wrote manual review pack to {args.out}")

if __name__ == "__main__":
    main()
