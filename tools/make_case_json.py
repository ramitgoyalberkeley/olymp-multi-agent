import argparse, json, csv, os, ast
from typing import Any, Dict, List

def load_jsonl(path: str) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f]

def parse_task_field(task_field: Any) -> str:
    """task_field may be a plain string or a JSON-encoded string with a 'task' key."""
    if isinstance(task_field, str) and task_field.strip().startswith("{"):
        try:
            obj = json.loads(task_field)
            return obj.get("task", task_field)
        except Exception:
            return task_field
    return str(task_field)

def count_agents(trace: List[Dict[str, Any]]) -> int:
    names = {step.get("agent") for step in trace if isinstance(step, dict)}
    return len([n for n in names if n])

# Short (handy) definitions for the MAST labels we’re likely to use.
MAST_DEF = {
    "1.3 Step Repetition": "Unnecessary repetition of a step/phase with no progress.",
    "1.4 Loss of Conversation History": "Context/history drops or is ignored.",
    "1.5 Unaware of Termination Conditions": "Fails to respect stopping criteria; loops or halts wrongly.",
    "2.2 Fail to Ask for Clarification": "Does not ask for needed info when problem/spec is unclear.",
    "2.3 Task Derailment": "Drifts away from the stated goal or irrelevant reasoning/actions.",
    "2.5 Ignored Other Agent's Input": "Doesn’t incorporate other agent’s feedback/recommendations.",
    "2.6 Action-Reasoning Mismatch": "What’s done/output conflicts with the stated reasoning/conclusion.",
    "3.1 Premature Termination": "Ends before verification/required outputs are completed.",
    "3.2 Weak Verification": "Verification exists but is superficial/incomplete; misses issues.",
    "3.3 No or Incorrect Verification": "No verification at all or wrong verification; lets errors through.",
}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", required=True, help="MAS JSONL with traces (e.g., logs/mas_seed42.with_success.jsonl)")
    ap.add_argument("--manual", required=True, help="CSV with columns: problem_id,success,failure_modes,notes")
    ap.add_argument("--out", required=True, help="Path to write case_studies.json")
    ap.add_argument("--limit", type=int, default=None, help="Optional max number of rows from manual to emit")
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    # Load logs
    records = load_jsonl(args.logs)
    rec_by_id = {int(r.get("problem_id")): r for r in records if "problem_id" in r}

    # Load manual annotations
    manual_rows: List[Dict[str, Any]] = []
    with open(args.manual, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if not row.get("problem_id"):
                continue
            pid = int(row["problem_id"])
            success = int(str(row.get("success", "0")).strip() or "0")
            raw_modes = str(row.get("failure_modes", "")).strip()
            failure_modes = [m.strip() for m in raw_modes.split(";") if m.strip()]
            notes = str(row.get("notes", "")).strip()
            manual_rows.append({"problem_id": pid, "success": success,
                                "failure_modes": failure_modes, "notes": notes})

    if args.limit is not None:
        manual_rows = manual_rows[: args.limit]

    cases = []
    for m in manual_rows:
        pid = m["problem_id"]
        rec = rec_by_id.get(pid, {})
        task_text = parse_task_field(rec.get("task", ""))
        trace = rec.get("trace", [])
        num_agents = count_agents(trace) or 1

        # build identified_failure_modes as failure_mode_1, failure_mode_2, ...
        fm_dict: Dict[str, Dict[str, str]] = {}
        for idx, label in enumerate(m["failure_modes"], start=1):
            fm_dict[f"failure_mode_{idx}"] = {
                "name": label,
                "definition": MAST_DEF.get(label, "N/A"),
                "example_from_the_trace": m.get("notes", ""),
            }

        # include MAST judge outputs for comparison if present
        mast_labels = rec.get("mast_failure_modes", [])
        mast_rationale = rec.get("mast_rationale", "")

        # optional: include concise final/gold for context if present in rec
        final_text = rec.get("pred")
        gold_text = rec.get("gold")

        case = {
            "problem_id": pid,
            "task": task_text,
            "trace": trace,  # full trace as captured by your logger
            "num_agents": num_agents,
            "identified_failure_modes": fm_dict,
            "summary": {
                "manual_success": m["success"],
                "manual_labels": m["failure_modes"],
                "notes": m["notes"],
                "model_final": final_text,
                "gold": gold_text,
                "mast_judge": {
                    "labels": mast_labels,
                    "rationale": mast_rationale
                },
            },
        }
        cases.append(case)

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(cases, f, indent=2, ensure_ascii=False)

    print(f"Wrote {len(cases)} case(s) to {args.out}")

if __name__ == "__main__":
    main()
