# save as scripts/posthoc_risk_ratios.py
import json, sys, math
from collections import Counter, defaultdict

def read_jsonl(p):
    with open(p, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)

def main(path):
    rows = list(read_jsonl(path))
    N = len(rows)
    all_labels = set()
    for r in rows:
        all_labels.update(r.get("mast_failure_modes", []))
    all_labels = sorted(all_labels)

    total_fail = sum(1 - int(r.get("success", 0)) for r in rows)
    eps = 1e-9
    out = []
    for L in all_labels:
        with_L = [r for r in rows if L in set(r.get("mast_failure_modes", []))]
        without_L = [r for r in rows if L not in set(r.get("mast_failure_modes", []))]
        nL, nNL = len(with_L), len(without_L)
        fail_L = sum(1 - int(r.get("success", 0)) for r in with_L)
        fail_NL = sum(1 - int(r.get("success", 0)) for r in without_L)
        pL = fail_L / (nL + eps)
        pNL = fail_NL / (nNL + eps)
        rr = (pL + eps) / (pNL + eps)
        out.append((rr, L, nL, pL, nNL, pNL))

    out.sort(reverse=True)
    print("label\trisk_ratio\tP(fail|L)\tP(fail|~L)\tsupport_L\tsupport_~L")
    for rr, L, nL, pL, nNL, pNL in out:
        print(f"{L}\t{rr:.3f}\t{pL:.3f}\t{pNL:.3f}\t{nL}\t{nNL}")

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("usage: python scripts/posthoc_risk_ratios.py logs/mas_mast_tags.v2.jsonl")
        sys.exit(1)
    main(sys.argv[1])
