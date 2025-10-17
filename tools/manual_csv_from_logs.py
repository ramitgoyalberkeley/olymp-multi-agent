#!/usr/bin/env python3
import json, csv, argparse, random, os

def load_jsonl(p):
    with open(p, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", required=True, help="Your MAS run logs JSONL (e.g., logs/mas_seed42.jsonl)")
    ap.add_argument("--out", required=True, help="Output CSV for manual MAST annotations")
    ap.add_argument("--n", type=int, default=5, help="How many to sample (default 5)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--include_trace", action="store_true", help="Include trimmed trace text to assist annotators")
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    data = load_jsonl(args.logs)

    # sample n unique problem_ids deterministically
    random.seed(args.seed)
    by_pid = {}
    for rec in data:
        by_pid[rec.get("problem_id")] = rec
    pids = list(by_pid.keys())
    random.shuffle(pids)
    sample = [by_pid[pid] for pid in pids[: args.n]]

    # CSV columns (failure_modes = semicolon-separated official MAST tags)
    fields = ["problem_id", "success", "failure_modes", "notes"]
    if args.include_trace:
        fields.append("trace_excerpt")

    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for rec in sample:
            row = {
                "problem_id": rec.get("problem_id"),
                "success": rec.get("success", 0),
                "failure_modes": "",  # fill with MAST tag names, e.g. "Instruction-Following; Reasoning-Error"
                "notes": "",
            }
            if args.include_trace:
                # Try to pack a short, readable snippet from the trace
                trace = rec.get("trace", [])
                text = []
                for step in trace[:6]:
                    agent = step.get("agent", "")
                    out = step.get("output", "")
                    if out:
                        out = out.strip().splitlines()
                        out = " ".join(out[:3])[:400]
                        text.append(f"{agent}: {out}")
                row["trace_excerpt"] = " | ".join(text)
            w.writerow(row)

    print(f"Wrote manual CSV to {args.out}. Fill 'failure_modes' with OFFICIAL MAST tags (semicolon-separated).")

if __name__ == "__main__":
    main()
