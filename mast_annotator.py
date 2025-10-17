# mast_annotator.py
import argparse, json, re, sys, math
from collections import Counter, defaultdict
from typing import List, Dict, Any
from openai import OpenAI

# --- New: explicit verification-claim regex (used to gate 3.3) ---
VERIFY_CLAIM_RE = (
    r'(verify|verified|verification|check(ed)?|double[- ]check|sanity\s*check|'
    r'validate(d)?|validated|prove(d)?|proof|recompute|computed|substitut(e|ion)|'
    r'plug(ging)?\s*(in)?|cross[- ]check|unit\s*test|simulate(d)?)'
)

TAXONOMY = {
    "2.3 Task Derailment": "Loses sight of the stated task or subgoal; pursues irrelevant steps without justification.",
    "2.5 Ignored Other Agent's Input": "Fails to incorporate clear feedback/instructions from another agent when it should.",
    "2.6 Action-Reasoning Mismatch": "What is done/output conflicts with the agent's stated reasoning or plan.",
    "3.2 Weak Verification": "A check exists but is superficial/incomplete; would miss obvious issues.",
    "3.3 No or Incorrect Verification": "No check where required, or a check that is wrong/misapplied, allowing errors to pass."
}

SYS_TEMPLATE = """You are an expert judge of multi-agent traces. 
You will label failure modes TURN-BY-TURN and also provide a CASE summary.

IMPORTANT PRINCIPLES
- Judge the *process quality*, not just final correctness. A correct final answer does not erase process failures.
- Only assign a label when there is evidence in the text. Quote a short evidence span when you can.
- Use the provided taxonomy exactly; do not invent new labels.

HARD CONSTRAINTS (read carefully)
- ROLE GATING:
  • Critic/Verifier may use "3.2 Weak Verification". Use "3.3 No or Incorrect Verification" **only** if the Critic explicitly claims a check
    (e.g., "verified by substitution", "computed", "proved") and that check is wrong or contradicts requirements.
  • Solver/Arbiter may trigger 3.3 when they claim verification and it is wrong. Otherwise prefer 3.2 for superficial checks.
- MATERIALITY:
  • Apply 3.3 or 2.6 **only** if the issue is likely to change correctness or mislead the team (i.e., not cosmetic).
  • If unsure whether it affects outcome, prefer 3.2 over 3.3, or leave unlabeled.
- SPECIFIC EVIDENCE:
  • For 2.6 Action-Reasoning Mismatch, quote the *contradiction* (two snippets that don’t align) or a line where the action/result
    conflicts with the stated plan/derivation.
  • For 3.3, quote the claimed check and the reason it’s wrong/invalid (not just "ok").
- "ok"/"looks good"/empty check ≠ 3.3. That is 3.2.
- "2.5 Ignored Other Agent’s Input" requires: (i) a prior explicit instruction, and (ii) a later turn that proceeds contrary without justification.
  Quote both turns (or clearly reference the earlier one).

ROLES & FORMAT (example)
- Roles may include: Planner, Solver, Critic, Arbiter (or a subset).
- Turn format you will see:
  [turn_index] Agent=<NAME> | Text=<MESSAGE BODY>

TAXONOMY (use exact names)
{taxonomy_block}

OUTPUT SCHEMA (MUST be strict JSON)
{{
  "turn_labels": [  // zero or more
    {{
      "turn": <int 1-based>,
      "agent": "<agent name>",
      "modes": ["2.6 Action-Reasoning Mismatch", "3.3 No or Incorrect Verification"],  // names from taxonomy
      "evidence": "<short quote (<= 25 words) that supports the label>"
    }}
  ],
  "case_labels": ["..."],  // union of modes across turns, deduped
  "severity": {{
    // optional: coarse severity for each case label. One of "low","medium","high".
    // omit keys you can't justify.
  }},
  "notes": "<1-3 sentences summarizing why these labels apply; do NOT discuss final correctness unless it informs process quality>"
}}
"""

USR_TEMPLATE = """JUDGE THIS TRACE

META
- num_agents: {num_agents}
- roles_present: {roles_present}
- success_flag (for analysis only): {success_flag}  // Do NOT use success to suppress labels.

TRACE (turn-by-turn)
{turns}

TASK (for reference)
{task}

RETURN: Strict JSON per the schema.
"""

def _json_loads_loose(s: str):
    """Best-effort JSON parse that trims code fences and grabs the largest {{...}} block."""
    s = s.strip()
    # remove ``` fences if present
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?", "", s.strip(), flags=re.IGNORECASE).strip()
        s = s[:-3] if s.endswith("```") else s
    # grab first/last braces
    start = s.find("{")
    end = s.rfind("}")
    if start >= 0 and end > start:
        s = s[start:end+1]
    return json.loads(s)

def _collect_roles(trace: List[Dict[str, Any]]) -> List[str]:
    roles = []
    for t in trace or []:
        a = t.get("agent")
        if isinstance(a, str) and a not in roles:
            roles.append(a)
    return roles

def _format_turns(trace: List[Dict[str, Any]], max_chars: int = 24000) -> str:
    """Format turns as lines. Truncate gracefully if extremely long."""
    lines = []
    for i, t in enumerate(trace or [], start=1):
        agent = t.get("agent", "Agent")
        txt = t.get("output", "") or ""
        # normalize whitespace
        txt = re.sub(r"\s+", " ", str(txt)).strip()
        lines.append(f"[{i}] Agent={agent} | Text={txt}")
    blob = "\n".join(lines)
    if len(blob) <= max_chars:
        return blob
    # truncate middle if huge
    head = blob[: max_chars // 2]
    tail = blob[- max_chars // 2 :]
    return head + "\n...[TRUNCATED]...\n" + tail

def _taxonomy_block() -> str:
    parts = []
    for k, v in TAXONOMY.items():
        parts.append(f"- {k}: {v}")
    return "\n".join(parts)

def _call_judge(client: OpenAI, model: str, system: str, user: str, temperature: float = 0.0, max_tokens: int = 700):
    resp = client.chat.completions.create(
        model=model,
        temperature=temperature,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        max_tokens=max_tokens,
    )
    content = resp.choices[0].message.content
    try:
        return json.loads(content)
    except Exception:
        return _json_loads_loose(content)

def _aggregate_case_labels(turn_labels: List[Dict[str, Any]]) -> List[str]:
    labset = []
    for tl in (turn_labels or []):
        for m in tl.get("modes", []):
            if m in TAXONOMY and m not in labset:
                labset.append(m)
    return labset

def annotate_record(client: OpenAI, model: str, rec: Dict[str, Any]) -> Dict[str, Any]:
    trace = rec.get("trace") or []
    roles_present = _collect_roles(trace)
    num_agents = rec.get("num_agents") or len(roles_present) or None
    turns_str = _format_turns(trace)
    success_flag = int(rec.get("success", 0))

    system = SYS_TEMPLATE.format(taxonomy_block=_taxonomy_block())
    user = USR_TEMPLATE.format(
        num_agents=num_agents,
        roles_present=roles_present,
        success_flag=success_flag,
        turns=turns_str,
        task=rec.get("task", "") or "",
    )

    out = {
        "problem_id": rec.get("problem_id"),
        "success": success_flag,
        "mast_failure_modes": [],
        "mast_detail": {},
    }

    try:
        judged = _call_judge(client, model, system, user)

        # --- Post-process turn labels for role/materiality alignment ---
        raw_turn_labels = judged.get("turn_labels", []) if isinstance(judged, dict) else []
        turn_labels = []
        for tl in raw_turn_labels:
            agent = (tl.get("agent") or "").lower()
            modes = tl.get("modes") or []
            ev = (tl.get("evidence") or "").lower()
            new_modes = []
            for m in modes:
                # 2.5: evidence must clearly point back to an earlier explicit instruction (slightly looser gate)
                if m == "2.5 Ignored Other Agent's Input":
                    points_back = (
                        re.search(r'\[\s*\d+\s*\]', ev) or                 # [12]
                        re.search(r'\bturn\s*\d+\b', ev) or                # turn 12
                        ('"' in ev and ev.count('"') >= 2) or              # two quoted spans
                        re.search(r'\b(earlier|previous|prior|above)\b', ev) or
                        re.search(r'\b(as (instructed|asked|told|requested))\b', ev)
                    )
                    if not points_back:
                        continue

                # Demote critic bare "ok" from 3.3 -> 3.2
                if m == "3.3 No or Incorrect Verification" and ("critic" in agent) and re.search(r'\bok\b|\"ok\"\s*:\s*true', ev):
                    m = "3.2 Weak Verification"

                # New: 3.3 must include an explicit verification claim; otherwise demote to 3.2
                if m == "3.3 No or Incorrect Verification":
                    if not re.search(VERIFY_CLAIM_RE, ev):
                        m = "3.2 Weak Verification"

                # Materiality gate for 3.3 and 2.6 (impact/contradiction indicators)
                if m in ("3.3 No or Incorrect Verification", "2.6 Action-Reasoning Mismatch"):
                    if not re.search(r'(incorrect|wrong|error|fails?|invalid|contradic|mismatch|does not (follow|match|satisfy)|violat|inconsistent|counterexample)', ev):
                        if m == "3.3 No or Incorrect Verification":
                            m = "3.2 Weak Verification"
                        else:
                            continue

                new_modes.append(m)

            if new_modes:
                tl = dict(tl)
                tl["modes"] = sorted(set(new_modes))
                turn_labels.append(tl)

        # --- Derive case labels strictly from post-processed turns (prevents stale labels) ---
        labels_from_turns = _aggregate_case_labels(turn_labels)
        case_labels = judged.get("case_labels", []) if isinstance(judged, dict) else []
        if case_labels:
            case_labels = [m for m in case_labels if m in labels_from_turns]
        else:
            case_labels = labels_from_turns

        # Optional: severity-aware filtering of case labels
        severity_raw = (judged.get("severity", {}) or {})
        severity_clean = {k: v for k, v in severity_raw.items() if k in TAXONOMY}
        high = {k for k, v in severity_clean.items() if v == "high"}

        # Filter to known taxonomy (and keep stable ordering)
        clean_labels = [m for m in case_labels if m in TAXONOMY]
        # If you want only high-impact case labels, uncomment:
        # if high:
        #     clean_labels = [m for m in clean_labels if m in high]

        out["mast_failure_modes"] = clean_labels
        out["mast_detail"] = {
            "turn_labels": turn_labels,
            "notes": judged.get("notes", ""),
            "severity": severity_clean,
        }
    except Exception as e:
        out["mast_failure_modes"] = []
        out["mast_detail"] = {"error": f"{type(e).__name__}: {e}"}
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", required=True, help="Input JSONL with traces (must include problem_id, trace[])")
    ap.add_argument("--out", required=True, help="Output JSONL with {problem_id, mast_failure_modes, success, mast_detail}")
    ap.add_argument("--model", required=True, help="OpenAI chat model name, e.g., gpt-4o")
    ap.add_argument("--temp", type=float, default=0.0)
    ap.add_argument("--max_tokens", type=int, default=700)
    args = ap.parse_args()

    client = OpenAI()

    n, nonempty = 0, 0
    with open(args.out, "w", encoding="utf-8") as fout, open(args.logs, "r", encoding="utf-8") as fin:
        for line in fin:
            if not line.strip():
                continue
            rec = json.loads(line)
            ann = annotate_record(client, args.model, rec)
            if ann.get("mast_failure_modes"):
                nonempty += 1
            # keep only the columns analyze.py expects, plus detail (harmless)
            outrow = {
                "problem_id": ann.get("problem_id"),
                "mast_failure_modes": ann.get("mast_failure_modes"),
                "success": ann.get("success", 0),
                "mast_detail": ann.get("mast_detail", {}),
            }
            fout.write(json.dumps(outrow, ensure_ascii=False) + "\n")
            n += 1

    print(f"Saved {args.out} | records={n}, with_nonempty_labels={nonempty}")

if __name__ == "__main__":
    main()