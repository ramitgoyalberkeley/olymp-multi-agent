from typing import Any, Dict, List, Optional, Tuple
import time, json

from dataclasses import dataclass

from langchain_openai import ChatOpenAI
from langchain.schema import SystemMessage, HumanMessage
from sympy import simplify, sympify
from sympy.parsing.latex import parse_latex

def now_ms() -> int:
    return int(time.time() * 1000)

def truncate(s: str, n: int = 2000) -> str:
    return (s[:n] + " ...") if s and len(s) > n else s

def numeric_equiv(a: str, b: str) -> bool:
    try:
        try:
            ax = parse_latex(a)
        except Exception:
            ax = sympify(a)
        try:
            bx = parse_latex(b)
        except Exception:
            bx = sympify(b)
        return simplify(ax - bx) == 0
    except Exception:
        return a.strip() == b.strip()

@dataclass
class LLMConfig:
    model: str = "gpt-4o"
    temperature: float = 0.2
    timeout: int = 60

class BaseAgent:
    def __init__(self, name: str, sys_prompt: str, llm_cfg: LLMConfig) -> None:
        self.name = name
        self.llm = ChatOpenAI(model=llm_cfg.model, temperature=llm_cfg.temperature, timeout=llm_cfg.timeout)
        self.sys_prompt = sys_prompt

    def _call(self, user_content: str) -> Tuple[str, Dict[str, int]]:
        start = now_ms()
        resp = self.llm.invoke([SystemMessage(content=self.sys_prompt), HumanMessage(content=user_content)])
        end = now_ms()
        text = resp.content if hasattr(resp, "content") else str(resp)
        return text, {"latency_ms": end - start}

PLANNER_SYS = """You are a math task planner. Decide whether the problem is trivial or requires decomposition.
Return a JSON with keys: {"plan": "trivial" | "decompose", "notes": "..."}.
Be concise.
"""

SOLVER_SYS = """You are a careful competition-math solver. Work step-by-step internally, but only output:
1) a short clean solution (no private scratchwork),
2) the final result as LaTeX \\boxed{...} on a new line.
If the problem asks for proof, write a brief proof and still present a single boxed numerical/formula endpoint if applicable.
Avoid hallucinating diagrams or external references.
"""

CRITIC_SYS = """You are a math critic verifying a proposed solution. Check:
- Logical soundness of steps,
- Algebra/calculus correctness,
- Answer format (must include \\boxed{...}),
- Units if relevant.
Return JSON: {"ok": true|false, "issues": ["..."], "suggestion": "..."}
Be terse and specific.
"""

ARBITER_SYS = """You arbitrate between Solver and Critic. Decide to ACCEPT or REVISE.
Return JSON: {"action": "accept" | "revise", "notes": "..."}.
Keep it brief.
"""

class PlannerAgent(BaseAgent):
    def __init__(self, llm_cfg: LLMConfig):
        super().__init__("Planner", PLANNER_SYS, llm_cfg)
    def plan(self, problem: str) -> Dict[str, Any]:
        out, meta = self._call(problem)
        return {"raw": out, "meta": meta}

class SolverAgent(BaseAgent):
    def __init__(self, llm_cfg: LLMConfig):
        super().__init__("Solver", SOLVER_SYS, llm_cfg)
    def solve(self, problem: str, hint: Optional[str] = None) -> Dict[str, Any]:
        prompt = problem if not hint else problem + "\n\n[Critic hint]\n" + hint
        out, meta = self._call(prompt)
        return {"raw": out, "meta": meta}

class CriticAgent(BaseAgent):
    def __init__(self, llm_cfg: LLMConfig):
        super().__init__("Critic", CRITIC_SYS, llm_cfg)
    def critique(self, problem: str, solution: str) -> Dict[str, Any]:
        msg = f"Problem:\n{problem}\n\nProposed solution:\n{solution}"
        out, meta = self._call(msg)
        return {"raw": out, "meta": meta}

class ArbiterAgent(BaseAgent):
    def __init__(self, llm_cfg: LLMConfig):
        super().__init__("Arbiter", ARBITER_SYS, llm_cfg)
    def decide(self, critic_json: str) -> Dict[str, Any]:
        out, meta = self._call(critic_json)
        return {"raw": out, "meta": meta}

def run_workflow(problem: str, llm_cfg: LLMConfig, max_iters: int = 2) -> Dict[str, Any]:
    planner = PlannerAgent(llm_cfg)
    solver = SolverAgent(llm_cfg)
    critic = CriticAgent(llm_cfg)
    arbiter = ArbiterAgent(llm_cfg)

    trace: List[Dict[str, Any]] = []
    plan = planner.plan(problem)
    trace.append({"agent": "Planner", "output": plan["raw"], "meta": plan["meta"]})

    hint = None
    sol_raw = ""
    for it in range(max_iters):
        sol = solver.solve(problem, hint=hint)
        sol_raw = sol["raw"]
        trace.append({"agent": "Solver", "iteration": it+1, "output": truncate(sol_raw, 4000), "meta": sol["meta"]})

        crt = critic.critique(problem, sol_raw)
        trace.append({"agent": "Critic", "iteration": it+1, "output": truncate(crt["raw"], 4000), "meta": crt["meta"]})

        ok = False
        suggestion = None
        try:
            j = json.loads(crt["raw"])
            ok = bool(j.get("ok", False))
            suggestion = j.get("suggestion")
        except Exception:
            suggestion = "Please re-check steps and ensure a single \\boxed{...} final answer."

        arb = arbiter.decide(crt["raw"])
        trace.append({"agent": "Arbiter", "iteration": it+1, "output": truncate(arb["raw"], 2000), "meta": arb["meta"]})

        action = "revise"
        try:
            a = json.loads(arb["raw"])
            action = a.get("action", "revise").lower()
        except Exception:
            pass

        if ok and action == "accept":
            break
        hint = suggestion or "Tighten algebra and format; include \\boxed{...}."

    return {"final_solution": sol_raw, "trace": trace, "num_agents": 4}