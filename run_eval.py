import argparse, os, json, re
from typing import Dict, Any, List
from tqdm import tqdm

from tools.io_utils import load_testset, sample_indices, normalize_answer
from agents import LLMConfig, run_workflow
from langchain_openai import ChatOpenAI
from langchain.schema import SystemMessage, HumanMessage

def extract_boxed(ans: str) -> str:
    if not ans:
        return ""
    m = re.findall(r"\\boxed\{([^}]*)\}", ans)
    if m:
        return m[-1].strip()
    return ans.strip()

def eval_em(pred: str, gold: str) -> int:
    p = normalize_answer(extract_boxed(pred))
    g = normalize_answer(gold)
    return int(p == g)

def zero_shot(llm_model: str, problem: str) -> str:
    llm = ChatOpenAI(model=llm_model, temperature=0.2, timeout=60)
    sys = "Solve the math problem. Output the final result as LaTeX \\boxed{...} at the end."
    resp = llm.invoke([SystemMessage(content=sys), HumanMessage(content=problem)])
    return resp.content if hasattr(resp, "content") else str(resp)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["baseline", "mas"], required=True)
    ap.add_argument("--model", default="gpt-4o")
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sample-size", type=int, default=50)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-iters", type=int, default=2)
    ap.add_argument("--num-agents", type=int, default=4)
    args = ap.parse_args()

    data = load_testset(args.data)
    idx = sample_indices(len(data), args.sample_size, args.seed)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    fw = open(args.out, "w", encoding="utf-8")

    acc = 0
    for k in tqdm(idx, desc=f"mode={args.mode}"):
        item = data[k]
        q = item.get("question") or item.get("input") or item.get("prompt") or json.dumps(item)
        gold = item.get("answer", "")

        if args.mode == "baseline":
            pred = zero_shot(args.model, q)
            tr = [{"agent": "Baseline", "output": pred}]
            rec = {
                "problem_id": k,
                "task": q,
                "trace": tr,
                "num_agents": 1,
                "gold": gold,
                "pred": pred,
                "identified_failure_modes": {},
                "summary": ""
            }
        else:
            wf = run_workflow(q, LLMConfig(model=args.model, temperature=0.2, timeout=90), max_iters=args.max_iters)
            pred = wf["final_solution"]
            rec = {
                "problem_id": k,
                "task": q,
                "trace": wf["trace"],
                "num_agents": wf["num_agents"],
                "gold": gold,
                "pred": pred,
                "identified_failure_modes": {},
                "summary": ""
            }

        em = eval_em(rec["pred"], rec["gold"])
        rec["success"] = int(em)
        fw.write(json.dumps(rec, ensure_ascii=False) + "\n")
        acc += em

    fw.close()
    print(f"Saved {args.out}. Accuracy={acc}/{len(idx)} = {acc/len(idx):.3f}")

if __name__ == "__main__":
    main()
