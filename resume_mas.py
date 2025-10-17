import json, argparse, os, re
from tools.io_utils import load_testset, sample_indices, normalize_answer
from agents import LLMConfig, run_workflow

def extract_boxed(ans: str) -> str:
    if not ans: return ""
    m = re.findall(r"\\boxed\\{([^}]*)\\}", ans)
    return (m[-1].strip() if m else ans.strip())

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--logs", required=True)
ap.add_argument("--model", default="gpt-4o")
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--sample-size", type=int, default=50)
ap.add_argument("--max-iters", type=int, default=3)
args = ap.parse_args()

data = load_testset(args.data)
idx = sample_indices(len(data), args.sample_size, args.seed)

done = set()
if os.path.exists(args.logs):
    with open(args.logs, "r", encoding="utf-8") as f:
        for line in f:
            try:
                r = json.loads(line)
                if "problem_id" in r:
                    done.add(r["problem_id"])
            except Exception:
                pass

todo = [k for k in idx if k not in done]
print(f"Already have {len(done)}/{len(idx)}; resuming {len(todo)}")

os.makedirs(os.path.dirname(args.logs), exist_ok=True)
with open(args.logs, "a", encoding="utf-8") as fw:
    for i, k in enumerate(todo, 1):
        item = data[k]
        q = item.get("question") or item.get("input") or item.get("prompt") or json.dumps(item)
        gold = item.get("answer", "")
        wf = run_workflow(q, LLMConfig(model=args.model, temperature=0.2, timeout=120), max_iters=args.max_iters)
        pred = wf["final_solution"]
        rec = {
            "problem_id": k,
            "task": q,
            "trace": wf["trace"],
            "num_agents": wf["num_agents"],
            "gold": gold,
            "pred": pred,
        }
        em = int(normalize_answer(extract_boxed(rec["pred"])) == normalize_answer(rec["gold"]))
        rec["success"] = em
        fw.write(json.dumps(rec, ensure_ascii=False) + "\\n")
        print(f"[resume] {i}/{len(todo)} problem_id={k} success={em}")
