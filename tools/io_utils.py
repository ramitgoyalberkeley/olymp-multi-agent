import json, re
from typing import Dict, Any, List
import numpy as np

def load_testset(path: str) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data

def sample_indices(n_total: int, sample_size: int, seed: int) -> List[int]:
    rng = np.random.RandomState(seed)
    idx = np.arange(n_total)
    rng.shuffle(idx)
    return idx[:sample_size].tolist()

def normalize_answer(ans: str) -> str:
    if ans is None:
        return ""
    s = ans.strip()
    s = re.sub(r"\\boxed\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\s+", " ", s)
    return s
