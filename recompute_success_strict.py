import argparse, json, re, ast
from fractions import Fraction

# ---------------- regexes ----------------
BOX_RE   = re.compile(r'\\boxed\s*\{([^{}]+)\}')
FRAC_RE  = re.compile(r'\\frac\s*\{\s*([^{}]+?)\s*\}\s*\{\s*([^{}]+?)\s*\}')
INLINE_DOLLAR = re.compile(r'\$([^$]+)\$')
NUM_TOK  = re.compile(r'[-+]?\d+(?:/\d+)?(?:\.\d+)?')

DATA_TEXT_KEYS = ["task","question","instruction","prompt","input","problem","text"]
LOG_TEXT_KEYS  = ["task","question","instruction","prompt","input"]

# ---------------- canonicalization ----------------
def canon(s: str) -> str:
    """Normalize an answer token for comparison."""
    if s is None:
        return ""
    s = s.strip()
    # strip wrappers
    s = re.sub(r'^\$|\$$', '', s)                   # $...$
    s = re.sub(r'^\\\(|\\\)$', '', s)               # \(...\)
    s = re.sub(r'^\\\[|\\\]$', '', s)               # \[...\]
    s = re.sub(r'\\boxed\s*\{(.+)\}$', r'\1', s)    # \boxed{...}
    # light latex cleanup
    s = s.replace(r'\left','').replace(r'\right','').replace('\\,','').replace('~','')
    s = s.replace(r'\dfrac','\\frac')
    # \frac{a}{b} -> a/b
    s = FRAC_RE.sub(lambda m: f"{m.group(1)}/{m.group(2)}", s)
    # remove whitespace and trailing dot
    s = re.sub(r'\s+', '', s).rstrip('.')
    return s

def numeric_equal(a: str, b: str) -> bool:
    """Exact rational equality (integers or a/b)."""
    def to_frac(x: str):
        if not x:
            return None
        try:
            if '/' in x:
                p, q = x.split('/', 1)
                return Fraction(int(p), int(q))
            return Fraction(int(x), 1)
        except Exception:
            return None
    fa, fb = to_frac(a), to_frac(b)
    return (fa is not None) and (fb is not None) and (fa == fb)

# ---------------- yhat extraction ----------------
def extract_pred_yhat(text: str) -> str:
    """Pull the model’s final scalar from solution text:
       prefer last \boxed{...}, else last $...$, else last number-like token."""
    if not isinstance(text, str):
        return ""
    m = BOX_RE.findall(text)
    if m:
        return canon(m[-1])
    m = INLINE_DOLLAR.findall(text)
    if m:
        return canon(m[-1])
    m = NUM_TOK.findall(text)
    return canon(m[-1]) if m else ""

def get_pred_text(rec: dict) -> str:
    """Prefer top-level 'pred'; else scan 'trace' outputs for the last content."""
    if isinstance(rec.get("pred"), str) and rec["pred"].strip():
        return rec["pred"]
    trace = rec.get("trace")
    if isinstance(trace, list) and trace:
        for step in reversed(trace):
            out = step.get("output") if isinstance(step, dict) else None
            if isinstance(out, str) and out.strip():
                return out
    return ""

# ---------------- inner task blob ----------------
def parse_inner_task_blob(task_field):
    """Return (dataset_problem_id, gold_list_raw, inner_task_text)."""
    if not isinstance(task_field, str) or not task_field.strip().startswith('{'):
        return None, [], None
    try:
        inner = json.loads(task_field)
    except Exception:
        return None, [], None
    pid = inner.get("problem_id", None)
    raw_gold = inner.get("gold", None)
    inner_text = inner.get("task") or inner.get("question") or inner.get("prompt") or None

    # normalize 'gold' to a *list of strings* even if it came as a stringified list
    gold_list = []
    if isinstance(raw_gold, list):
        gold_list = [str(x) for x in raw_gold]
    elif isinstance(raw_gold, str):
        # try JSON first
        try:
            v = json.loads(raw_gold)
            gold_list = v if isinstance(v, list) else [str(v)]
        except Exception:
            # try Python literal (e.g., "['$1003$']")
            try:
                v = ast.literal_eval(raw_gold)
                gold_list = v if isinstance(v, list) else [str(v)]
            except Exception:
                gold_list = [raw_gold]
    elif raw_gold is not None:
        gold_list = [str(raw_gold)]

    return pid, gold_list, inner_text

def _norm_pid(x):
    try:
        return str(int(x))
    except Exception:
        return str(x) if x is not None else None

def norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "")).strip()

# ---------------- gold loading ----------------
def _extract_gold_fields(ex):
    return ex.get("gold") or ex.get("answer") or ex.get("label") or ex.get("final_answer") or ex.get("solution")

def load_gold_maps_from_json(path: str):
    data = json.load(open(path, "r", encoding="utf-8"))
    if isinstance(data, dict) and "data" in data:
        data = data["data"]

    by_id, by_text, by_idx0, by_idx1 = {}, {}, {}, {}
    for idx, ex in enumerate(data):
        pid = _norm_pid(ex.get("problem_id") or ex.get("id"))
        gold = _extract_gold_fields(ex)
        if gold is None:
            continue
        gold_list = gold if isinstance(gold, list) else [gold]
        gold_list = [str(x) for x in gold_list]

        if pid is not None:
            by_id[pid] = gold_list

        t = norm_text(next((ex.get(k) for k in DATA_TEXT_KEYS if isinstance(ex.get(k), str) and ex.get(k).strip()), ""))
        if t:
            by_text[t] = gold_list

        by_idx0[str(idx)]   = gold_list
        by_idx1[str(idx+1)] = gold_list
    return by_id, by_text, by_idx0, by_idx1

def load_gold_maps_from_jsonl(path: str):
    by_id, by_text, by_idx0, by_idx1 = {}, {}, {}, {}
    with open(path, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            ex = json.loads(line)
            pid = _norm_pid(ex.get("problem_id") or ex.get("id"))
            gold = _extract_gold_fields(ex)
            if gold is None:
                continue
            gold_list = gold if isinstance(gold, list) else [gold]
            gold_list = [str(x) for x in gold_list]

            if pid is not None:
                by_id[pid] = gold_list

            t = norm_text(next((ex.get(k) for k in DATA_TEXT_KEYS if isinstance(ex.get(k), str) and ex.get(k).strip()), ""))
            if t:
                by_text[t] = gold_list

            by_idx0[str(idx)]   = gold_list
            by_idx1[str(idx+1)] = gold_list
    return by_id, by_text, by_idx0, by_idx1

# ---------------- gold normalization & scoring ----------------
def normalize_gold_list(gold_list):
    """Canon each option; split simple comma lists 'a,b' into separate tokens."""
    out = []
    for g in (gold_list or []):
        if not isinstance(g, str):
            g = str(g)
        g = canon(g)
        # split on commas unless likely part of a set/tuple
        if ',' in g and not re.search(r'\{[^}]*,[^}]*\}', g):
            out.extend([t for t in (x.strip() for x in g.split(',')) if t])
        else:
            out.append(g)
    # dedup while preserving order
    seen, uniq = set(), []
    for x in out:
        if x and x not in seen:
            uniq.append(x); seen.add(x)
    return uniq

def compute_success(yhat_final: str, gold_list):
    """Return (ok, yhat_norm, gold_norm_list)."""
    yhat_norm = canon(yhat_final)
    gold_norm = normalize_gold_list(gold_list)
    ok = 0
    for g in gold_norm:
        if yhat_norm == g or numeric_equal(yhat_norm, g):
            ok = 1
            break
    return ok, yhat_norm, gold_norm

# ---------------- main ----------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--gold_from", required=False, help=".json (subset) or .jsonl (logs-with-gold)")
    args = ap.parse_args()

    by_id = by_text = by_idx0 = by_idx1 = {}
    if args.gold_from:
        if args.gold_from.endswith(".json"):
            by_id, by_text, by_idx0, by_idx1 = load_gold_maps_from_json(args.gold_from)
        elif args.gold_from.endswith(".jsonl"):
            by_id, by_text, by_idx0, by_idx1 = load_gold_maps_from_jsonl(args.gold_from)
        else:
            raise ValueError("--gold_from must be .json or .jsonl")

    total = matched = succ = unmatched = 0

    with open(args.out, "w", encoding="utf-8") as out, open(args.inp, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            total += 1
            rec = json.loads(line)

            # 1) parse inner task blob for dataset problem id & gold
            inner_pid, inner_gold, inner_text = parse_inner_task_blob(rec.get("task", ""))
            rec["dataset_problem_id"] = inner_pid

            # 2) find gold list: prefer inner gold; else gold_by_id with dataset pid; else by text; else by index
            gold_list = inner_gold if inner_gold else None
            if (not gold_list) and inner_pid is not None and by_id:
                gold_list = by_id.get(_norm_pid(inner_pid))
            if (not gold_list):
                # text fallback (prefer inner_text if we have it)
                txt = norm_text(inner_text) if inner_text else norm_text(next((rec.get(k) for k in LOG_TEXT_KEYS if isinstance(rec.get(k), str) and rec.get(k).strip()), ""))
                if txt and by_text:
                    gold_list = by_text.get(txt)
            if (not gold_list) and by_idx0:
                gold_list = by_idx0.get(str(idx)) or by_idx1.get(str(idx+1))

            # 3) extract prediction
            pred_text = get_pred_text(rec)
            yhat_final = extract_pred_yhat(pred_text)

            # 4) score
            if gold_list:
                matched += 1
                ok, yhat_norm, gold_norm = compute_success(yhat_final, gold_list)
                rec["success"]    = int(ok)
                rec["yhat_final"] = yhat_norm
                rec["gold_norm"]  = gold_norm
                succ += int(ok)
            else:
                rec["success"]    = 0
                rec["yhat_final"] = canon(yhat_final)
                rec["gold_norm"]  = []
                unmatched += 1

            out.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"Lines: {total} | gold_by_id: {len(by_id)} | gold_by_text: {len(by_text)} "
          f"| with_gold: {matched} | successes: {succ} | unmatched: {unmatched}")

if __name__ == "__main__":
    main()