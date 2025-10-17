# recompute_success.py
import argparse, json, re, ast, math
from fractions import Fraction

BOXED_RE = re.compile(r"\\boxed\{([^{}]+)\}")
DOLLAR_RE = re.compile(r"\$([^$]+)\$")
FRAC_RE = re.compile(r"\\frac\s*\{([^{}]+)\}\s*\{([^{}]+)\}")
NUM_RE = re.compile(r"(?<![A-Za-z])[-+]?(?:\d+(?:\.\d+)?|\.\d+)(?:/\d+)?(?![A-Za-z])")

def _strip_tex(s: str) -> str:
    return s.replace(r"\,", "").replace(r"\ ", "").replace("{", "").replace("}", "").strip()

def _latex_frac_to_plain(expr: str) -> str:
    # Replace \frac{a}{b} → (a)/(b); apply repeatedly if nested
    prev = None
    cur = expr
    while prev != cur:
        prev = cur
        cur = FRAC_RE.sub(lambda m: f"({m.group(1)})/({m.group(2)})", cur)
    return cur

def _to_fraction_or_none(s: str):
    s = _strip_tex(_latex_frac_to_plain(s))
    s = s.replace(" ", "")
    # If it still contains non-numeric junk, try to pull last numeric token
    candidates = []
    # Prefer full string
    candidates.append(s)
    # Also scan explicit numeric tokens
    for m in NUM_RE.finditer(s):
        candidates.append(m.group(0))
    # Try from the end (most specific last)
    for t in reversed(candidates):
        try:
            if "/" in t:
                num, den = t.split("/")
                return Fraction(num.strip()), Fraction(den.strip())
            # Decimal or int: convert with Fraction for exactness when possible
            if "." in t:
                return Fraction(t), Fraction(1)
            return Fraction(int(t)), Fraction(1)
        except Exception:
            continue
    return None

def _equal_numeric(a, b) -> bool:
    # a, b are either (num, den) tuples or None
    if a is None or b is None:
        return False
    An, Ad = a
    Bn, Bd = b
    # Compare An/Ad == Bn/Bd
    return An*Bd == Bn*Ad

def extract_gold(rec):
    # gold is inside the JSON string at rec["task"], key "gold" like "['$1003$']" or "['$\\frac{49}{3}$']"
    task_str = rec.get("task", "")
    gold_raw = None
    try:
        task_obj = json.loads(task_str)
        gold_raw = task_obj.get("gold", None)
    except Exception:
        # Some logs might store a Python-list-as-string; try to grab substring
        pass

    # Normalize to string
    if isinstance(gold_raw, list) and gold_raw:
        gold_s = str(gold_raw[0])
    elif isinstance(gold_raw, str):
        gold_s = gold_raw
    else:
        # Fallback: try to parse Python repr list
        m = re.search(r"\[(.*?)\]", task_str)
        gold_s = m.group(1) if m else ""

    # Strip brackets/quotes/dollars
    gold_s = str(gold_s)
    try:
        # Often gold is like "['$1003$']" → literal_eval to ["$1003$"]
        lst = ast.literal_eval(gold_s) if gold_s.strip().startswith("[") else [gold_s]
        if isinstance(lst, (list, tuple)) and lst:
            gold_s = lst[0]
    except Exception:
        pass
    gold_s = gold_s.strip().strip("'").strip('"')
    gold_s = gold_s.replace("$", "")
    return gold_s

def extract_pred(rec):
    # Prefer \boxed{...} in rec["pred"]; fall back to last $...$; then last numeric
    pred = rec.get("pred", "") or ""
    if not isinstance(pred, str):
        pred = str(pred)

    # last \boxed
    boxed = BOXED_RE.findall(pred)
    if boxed:
        return boxed[-1]

    # last $...$
    dollars = DOLLAR_RE.findall(pred)
    if dollars:
        return dollars[-1]

    # last numeric token
    nums = NUM_RE.findall(pred)
    if nums:
        return nums[-1]

    # fallback: try last Solver output in trace
    trace = rec.get("trace", [])
    for step in reversed(trace or []):
        out = step.get("output", "")
        if not isinstance(out, str):
            continue
        bx = BOXED_RE.findall(out)
        if bx:
            return bx[-1]
        dl = DOLLAR_RE.findall(out)
        if dl:
            return dl[-1]
        nums = NUM_RE.findall(out)
        if nums:
            return nums[-1]
    return ""

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    updated = 0
    successes = 0
    total = 0

    with open(args.out, "w", encoding="utf-8") as w:
        for line in open(args.inp, "r", encoding="utf-8"):
            total += 1
            rec = json.loads(line)
            prev = rec.get("success", None)

            gold_s = extract_gold(rec)
            pred_s = extract_pred(rec)

            gold_num = _to_fraction_or_none(gold_s)
            pred_num = _to_fraction_or_none(pred_s)

            success = 1 if (gold_num and pred_num and _equal_numeric(pred_num, gold_num)) else 0
            rec["success"] = int(success)
            successes += success
            if prev != rec["success"]:
                updated += 1

            w.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"Processed: {total}, updated success field on: {updated}, successes: {successes}")

if __name__ == "__main__":
    main()