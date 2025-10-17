import json, random, argparse
from pathlib import Path

def load_dataset(path):
    with open(path,'r',encoding='utf-8') as f:
        txt = f.read()
    # try JSON array / dict with a list
    try:
        obj = json.loads(txt)
        if isinstance(obj, list):
            return obj
        if isinstance(obj, dict):
            for k in ['data','examples','items']:
                if k in obj and isinstance(obj[k], list):
                    return obj[k]
    except Exception:
        # fallback: JSONL
        return [json.loads(l) for l in txt.splitlines() if l.strip()]
    return obj

def pick_question(d):
    for k in ['question','problem','prompt','instruction','Problem','text','input','content','body']:
        if k in d and d[k]:
            return str(d[k])
    return ""

def pick_answer(d):
    for k in ['final_answer','answer','ground_truth','ans','solution','reference_answer']:
        if k in d and d[k]:
            return str(d[k])
    return ""

def pick_id(d, idx):
    for k in ['id','problem_id','qid','index']:
        if k in d and d[k] not in (None,""):
            try:
                return int(d[k])
            except Exception:
                return d[k]
    return idx

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--dataset', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('-n','--n', type=int, default=50)
    args=ap.parse_args()

    items=load_dataset(args.dataset)
    if len(items) < args.n:
        raise SystemExit(f"Dataset has only {len(items)} items")
    rng = random.Random(args.seed)
    idxs = rng.sample(range(len(items)), args.n)

    outp = Path(args.out)
    outp.parent.mkdir(parents=True, exist_ok=True)
    with outp.open('w',encoding='utf-8') as f:
        for i in idxs:
            d = items[i]
            rec = {
                "problem_id": pick_id(d, i),
                "task": pick_question(d),
                "gold": pick_answer(d),
                "source_index": i
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"Wrote {args.n} records to {args.out}")

if __name__=='__main__':
    main()
