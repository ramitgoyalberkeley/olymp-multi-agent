# analyze.py
import argparse, json, os, ast, math, textwrap
from typing import List, Dict, Any
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


def load_jsonl(path: str) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(x) for x in f]


def binarize(fm_list: List[str], universe: List[str]) -> List[int]:
    s = set(fm_list or [])
    return [1 if u in s else 0 for u in universe]


def _coerce_list_col(series: pd.Series) -> pd.Series:
    """
    Ensure each cell becomes a Python list.
    - If it's already a list -> keep it.
    - If it's NaN/None -> [].
    - If it's a string that looks like a JSON list -> ast.literal_eval it.
    - Otherwise -> [].
    """
    if series is None:
        return pd.Series([], dtype="object")
    return series.astype("object").apply(
        lambda v: v
        if isinstance(v, list)
        else ([] if (pd.isna(v) or v is None)
              else (ast.literal_eval(v) if isinstance(v, str) and v.strip().startswith("[") else []))
    )


def _json_sanitize(obj):
    """Convert NumPy/Pandas types to builtin JSON-safe types recursively."""
    if isinstance(obj, dict):
        return {str(k): _json_sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_json_sanitize(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return [_json_sanitize(v) for v in obj.tolist()]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        x = float(obj)
        return None if (math.isnan(x) or math.isinf(x)) else x
    if obj is None or isinstance(obj, (int, float, bool, str)):
        return obj
    # Fallback to string
    return str(obj)


# ---------- small helpers for nicer plots ----------
def _wrap_labels(labels: List[str], width: int = 18) -> List[str]:
    """Wrap long tick labels to multiple lines."""
    return [textwrap.fill(lbl, width=width) for lbl in labels]


def _save_bar_series(series_dict: Dict[str, int], path: str, title: str):
    if not series_dict:
        return
    labels = list(pd.Series(series_dict).sort_values(ascending=False).index)
    values = [series_dict[l] for l in labels]
    wrapped = _wrap_labels(labels, width=22)

    fig_w = max(5.5, 0.55 * len(labels))
    fig, ax = plt.subplots(figsize=(fig_w, 4.5))
    ax.bar(range(len(values)), values)
    ax.set_title(title)
    ax.set_ylabel("count")
    ax.set_xticks(range(len(values)))
    ax.set_xticklabels(wrapped, rotation=30, ha="right")
    ax.margins(x=0.01)
    fig.tight_layout()
    fig.subplots_adjust(bottom=0.28)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def _save_heatmap(mat: np.ndarray, labels: List[str], path: str, title: str):
    if mat.size == 0:
        return
    wrapped = _wrap_labels(labels, width=18)
    n = len(labels)
    size = max(4.5, 0.6 * n)   # scale square canvas with label count

    fig, ax = plt.subplots(figsize=(size, size))
    im = ax.imshow(mat, interpolation="nearest", aspect="equal")
    ax.set_title(title, pad=10)
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(wrapped, rotation=35, ha="right")
    ax.set_yticklabels(wrapped)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.subplots_adjust(bottom=0.30, left=0.30)
    fig.savefig(path, dpi=220)
    plt.close(fig)
# ---------------------------------------------------


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", required=True, help="MAS JSONL with per-problem success/preds")
    ap.add_argument("--mast", required=True, help="JSONL with MAST tags merged (output of mast_annotator.py)")
    ap.add_argument("--manual", required=False, help="CSV: problem_id,failure_modes,success,notes")
    ap.add_argument("--out", required=True, help="Write analysis JSON + plots to this folder/report.json")
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    mas = load_jsonl(args.logs)
    mast = load_jsonl(args.mast)

    df = pd.DataFrame(mas).set_index("problem_id")
    df_mast = pd.DataFrame(mast).set_index("problem_id")[["mast_failure_modes", "success"]]
    df = df.join(df_mast, how="left", rsuffix="_mast")

    # Manual annotations (optional)
    if args.manual and os.path.exists(args.manual):
        man = pd.read_csv(args.manual, comment="#")
        man["failure_modes_list"] = (
            man["failure_modes"]
            .fillna("")
            .apply(lambda s: [x.strip() for x in str(s).split(";") if x.strip()])
        )
        man = man.set_index("problem_id")
        df = df.join(
            man[["failure_modes_list", "success"]].rename(columns={"success": "manual_success"}),
            how="left"
        )

    # Coerce list-like columns safely
    mast_list_col = _coerce_list_col(df["mast_failure_modes"]) if "mast_failure_modes" in df.columns else pd.Series([[]]*len(df), index=df.index, dtype="object")
    manual_list_col = _coerce_list_col(df["failure_modes_list"]) if "failure_modes_list" in df.columns else pd.Series([[]]*len(df), index=df.index, dtype="object")

    # Build universes
    mast_modes = sorted({m for row in mast_list_col for m in (row or [])})
    manual_modes = sorted({m for row in manual_list_col for m in (row or [])})
    universe = sorted(set(mast_modes) | set(manual_modes))

    # One-hot encodings
    fm_mast = np.array([binarize(row, universe) for row in mast_list_col]) if len(universe) else np.zeros((len(df), 0), dtype=int)
    fm_man = np.array([binarize(row, universe) for row in manual_list_col]) if len(universe) else np.zeros((len(df), 0), dtype=int)

    # Success column (prefer MAS; fall back to MAST; else zeros)
    if "success" in df.columns:
        success_series = df["success"]
    elif "success_mast" in df.columns:
        success_series = df["success_mast"]
    else:
        success_series = pd.Series(0, index=df.index, dtype=int)
    success = success_series.fillna(0).astype(int).to_numpy()

    # Correlation of each mode with success (guard both stds)
    cor_with_success: Dict[str, float] = {}
    success_std = np.std(success) if success.size else 0.0
    for i, mode in enumerate(universe):
        feat_std = np.std(fm_mast[:, i]) if fm_mast.size else 0.0
        if fm_mast.shape[0] > 0 and feat_std > 0 and success_std > 0:
            cor = float(np.corrcoef(fm_mast[:, i], success)[0, 1])
        else:
            cor = float("nan")
        cor_with_success[mode] = cor

    # Jaccard between manual vs mast (per-mode)
    jaccard: Dict[str, float] = {}
    if fm_man.size > 0 and np.sum(fm_man) > 0:
        for i, mode in enumerate(universe):
            a = fm_mast[:, i] if fm_mast.size else np.zeros(len(df), dtype=int)
            b = fm_man[:, i]
            inter = int(np.sum((a == 1) & (b == 1)))
            union = int(np.sum((a == 1) | (b == 1)))
            jaccard[mode] = (float(inter) / float(union)) if union > 0 else float("nan")

    # ---------- Manual vs MAST: micro & per-mode P/R/F1 + Pearson ----------
    micro_tp = micro_fp = micro_fn = 0
    per_mode: Dict[str, Dict[str, Any]] = {}
    pearson_by_mode: Dict[str, float] = {}

    if fm_mast.size > 0 or fm_man.size > 0:
        for i, mode in enumerate(universe):
            a = fm_mast[:, i] if fm_mast.size else np.zeros(len(df), dtype=int)
            b = fm_man[:, i] if fm_man.size else np.zeros(len(df), dtype=int)

            tp = int(np.sum((a == 1) & (b == 1)))
            fp = int(np.sum((a == 1) & (b == 0)))
            fn = int(np.sum((a == 0) & (b == 1)))

            p = tp / (tp + fp) if (tp + fp) > 0 else float("nan")
            r = tp / (tp + fn) if (tp + fn) > 0 else float("nan")
            f1 = (2 * p * r) / (p + r) if (not math.isnan(p) and not math.isnan(r) and (p + r) > 0) else float("nan")

            per_mode[mode] = {
                "tp": tp, "fp": fp, "fn": fn,
                "precision": p, "recall": r, "f1": f1,
                "support_mast": int(np.sum(a)), "support_manual": int(np.sum(b)),
            }

            # Pearson corr between annotators for this mode (if both vary)
            if np.std(a) > 0 and np.std(b) > 0:
                pearson_by_mode[mode] = float(np.corrcoef(a, b)[0, 1])
            else:
                pearson_by_mode[mode] = float("nan")

            micro_tp += tp
            micro_fp += fp
            micro_fn += fn

    micro_precision = micro_tp / (micro_tp + micro_fp) if (micro_tp + micro_fp) > 0 else float("nan")
    micro_recall    = micro_tp / (micro_tp + micro_fn) if (micro_tp + micro_fn) > 0 else float("nan")
    micro_f1        = (2 * micro_precision * micro_recall) / (micro_precision + micro_recall) \
                        if (not math.isnan(micro_precision) and not math.isnan(micro_recall) and (micro_precision + micro_recall) > 0) \
                        else float("nan")
    micro = {
        "tp": micro_tp, "fp": micro_fp, "fn": micro_fn,
        "precision": micro_precision, "recall": micro_recall, "f1": micro_f1
    }
    # ----------------------------------------------------------------------

    # Counts and split by success/failure
    mast_counts_series = pd.Series([m for row in mast_list_col for m in (row or [])]).value_counts() if len(mast_list_col) else pd.Series(dtype="int64")
    man_counts_series  = pd.Series([m for row in manual_list_col for m in (row or [])]).value_counts() if len(manual_list_col) else pd.Series(dtype="int64")

    mast_success_series = pd.Series([m for row, s in zip(mast_list_col, success) if s == 1 for m in (row or [])]).value_counts() if len(mast_list_col) else pd.Series(dtype="int64")
    mast_failure_series = pd.Series([m for row, s in zip(mast_list_col, success) if s == 0 for m in (row or [])]).value_counts() if len(mast_list_col) else pd.Series(dtype="int64")

    # Plain ints
    mast_counts   = {k: int(v) for k, v in mast_counts_series.to_dict().items()}
    man_counts    = {k: int(v) for k, v in man_counts_series.to_dict().items()}
    mast_success  = {k: int(v) for k, v in mast_success_series.to_dict().items()}
    mast_failure  = {k: int(v) for k, v in mast_failure_series.to_dict().items()}

    # Plots
    outdir = os.path.dirname(args.out)
    _save_bar_series(mast_counts, os.path.join(outdir, "mast_distribution.png"),
                     "MAST LLM Annotator – Failure Mode Distribution")
    _save_bar_series(man_counts,  os.path.join(outdir, "manual_distribution.png"),
                     "Manual Annotation – Failure Mode Distribution")

    # Co-occurrence Heatmaps
    cooc_mast = None
    cooc_man = None
    if fm_mast.size > 0:
        cooc_mast = (fm_mast.T @ fm_mast).astype(int)
        _save_heatmap(cooc_mast, universe,
                      os.path.join(outdir, "mast_cooccurrence_heatmap.png"),
                      "MAST – Failure Mode Co-occurrence")
    if fm_man.size > 0 and np.sum(fm_man) > 0:
        cooc_man = (fm_man.T @ fm_man).astype(int)
        _save_heatmap(cooc_man, universe,
                      os.path.join(outdir, "manual_cooccurrence_heatmap.png"),
                      "Manual – Failure Mode Co-occurrence")

    def _mat_to_nested_dict(mat, labels):
        d = {}
        for i, r in enumerate(labels):
            d[r] = {}
            for j, c in enumerate(labels):
                d[r][c] = int(mat[i, j])
        return d

    report = {
        "universe_modes": universe,
        "correlation_with_success(MAST)": cor_with_success,
        "jaccard_manual_vs_mast": jaccard,
        "manual_vs_mast_micro": _json_sanitize(micro),
        "manual_vs_mast_per_mode": _json_sanitize(per_mode),
        "pearson_manual_mast_by_mode": _json_sanitize(pearson_by_mode),
        "mast_distribution": mast_counts,
        "mast_distribution_success_only": mast_success,
        "mast_distribution_failure_only": mast_failure,
    }
    if cooc_mast is not None:
        report["mast_cooccurrence"] = _mat_to_nested_dict(cooc_mast, universe)
    if cooc_man is not None:
        report["manual_cooccurrence"] = _mat_to_nested_dict(cooc_man, universe)

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(_json_sanitize(report), f, indent=2, ensure_ascii=False)

    print(f"Wrote analysis report to {args.out}")


if __name__ == "__main__":
    main()