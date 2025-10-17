# save as scripts/evidence_sanity.py
import json, sys, re
from collections import Counter

def read_jsonl(p):
    with open(p, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)

def main(path):
    bad, total = 0, 0
    bad_examples = []
    for r in read_jsonl(path):
        pid = r.get("problem_id")
        detail = r.get("mast_detail", {})
        tls = detail.get("turn_labels", []) or []
        trace = None  # not available here; we validate by presence in evidence text only
        for tl in tls:
            total += 1
            ev = (tl.get("evidence") or "").strip()
            # If evidence is too generic or missing, flag it
            if not ev or len(ev.split()) < 2:
                bad += 1
                bad_examples.append((pid, tl.get("turn"), tl.get("agent"), tl.get("modes"), ev, "missing/too_short"))
                continue
            # Heuristic: quotes like “OK”, “done”, “let’s go” are weak
            if re.fullmatch(r"(ok|okay|done|yes|no|continue|sure|got it|looks good)[\.\!]*", ev.strip().lower()):
                bad += 1
                bad_examples.append((pid, tl.get("turn"), tl.get("agent"), tl.get("modes"), ev, "generic"))
    rate = bad / total if total else 0.0
    print(f"total_turn_labels={total}  weak_or_missing_evidence={bad}  rate={rate:.3f}")
    for row in bad_examples[:30]:
        print("BAD", *row, sep="\t")

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("usage: python scripts/evidence_sanity.py logs/mas_mast_tags.v2.jsonl")
        sys.exit(1)
    main(sys.argv[1])
