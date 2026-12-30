"""Final-paper extension analyses for DriveLab (standard library only).

Reads the published per-sample predictions, regenerates the same paired datasets
with the published seeds, and adds:

  1. Bootstrap 95% CIs, paired McNemar tests and cost-sensitive analysis
  2. Confidence calibration (temperature scaling on validation) and selective abstention
  3. Hybrid ablation: hard-constraint override and opinion-pool weight sensitivity
  4. Class-prior distribution-shift evaluation

All outputs go to results/final/ (CSV + summary.json).  The script never tunes on
the test split: temperature and abstention thresholds are fitted on validation only.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

from engine import (
    bayes_inference,
    ds_inference,
    features,
    generate_dataset,
    infer,
    rule_inference,
    train_model,
)

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
OUT = RESULTS / "final"
LABELS = ("safe", "caution", "danger")
ALGORITHMS = {
    "rule": "确定性规则",
    "bayes_manual": "贝叶斯·专家参数",
    "bayes_learned": "贝叶斯·学习参数",
    "ds": "D-S·经典合成",
    "ds_discounted": "D-S·冲突修正",
    "hybrid": "混合推理",
}
SEED = 20261028
N_TRAIN, N_VAL, N_TEST = 2400, 300, 600
NOISE, MISSING, CONFLICT = 0.15, 0.03, 0.05
TRAIN_CORRUPTION = {"noise": 0.10, "missing": 0.03, "conflict": 0.04}


# ---------------------------------------------------------------------------------
# Basic helpers
# ---------------------------------------------------------------------------------


def seed_plan(seed: int = SEED, replicas: int = 3) -> list[dict]:
    return [
        {"replicate": i, "train": seed + 10_000 + i * 101,
         "validation": seed + 20_000 + i * 101, "test": seed + 30_000 + i * 101}
        for i in range(replicas)
    ]


def confusion(truth: Sequence[str], pred: Sequence[str]) -> list[list[int]]:
    idx = {k: i for i, k in enumerate(LABELS)}
    m = [[0] * 3 for _ in range(3)]
    for t, p in zip(truth, pred):
        m[idx[t]][idx[p]] += 1
    return m


def metric_from_matrix(m: list[list[int]]) -> dict:
    n = sum(sum(row) for row in m)
    f1s = []
    for i in range(3):
        tp = m[i][i]
        fp = sum(row[i] for row in m) - tp
        fn = sum(m[i]) - tp
        den = 2 * tp + fp + fn
        f1s.append(2 * tp / den if den else 0.0)
    danger = sum(m[2])
    safe = sum(m[0])
    return {
        "accuracy": sum(m[i][i] for i in range(3)) / n if n else 0.0,
        "macro_f1": statistics.mean(f1s),
        "dangerous_miss_rate": (m[2][0] + m[2][1]) / danger if danger else None,
        "false_brake_rate": m[0][2] / safe if safe else None,
        "n": n,
    }


def metrics(truth: Sequence[str], pred: Sequence[str]) -> dict:
    return metric_from_matrix(confusion(truth, pred))


def pct(x: float | None) -> float | None:
    return None if x is None else round(100.0 * x, 4)


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    for r in rows:
        for k in r:
            if k not in fields:
                fields.append(k)
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def bootstrap_metrics(truth: Sequence[str], pred: Sequence[str], n_boot: int = 1000, seed: int = 2026) -> dict:
    """Bootstrap 95% CIs for accuracy, macro F1, danger miss and false brake."""
    n = len(truth)
    ti = [LABELS.index(t) for t in truth]
    pi = [LABELS.index(p) for p in pred]
    rng = random.Random(seed)
    samples = {k: [] for k in ("accuracy", "macro_f1", "dangerous_miss_rate", "false_brake_rate")}
    for _ in range(n_boot):
        idx = [rng.randrange(n) for _ in range(n)]
        m = [[0, 0, 0], [0, 0, 0], [0, 0, 0]]
        for j in idx:
            m[ti[j]][pi[j]] += 1
        met = metric_from_matrix(m)
        for k in samples:
            if met[k] is not None:
                samples[k].append(met[k])
    out = {}
    for k, vals in samples.items():
        vals.sort()
        lo = vals[int(0.025 * (len(vals) - 1))]
        hi = vals[int(0.975 * (len(vals) - 1))]
        out[k] = {"lo": lo, "hi": hi}
    return out


def mcnemar(truth: Sequence[str], pred_a: Sequence[str], pred_b: Sequence[str]) -> dict:
    """McNemar test on paired correctness (a vs b); continuity-corrected chi-square."""
    b01 = sum(1 for t, a, b in zip(truth, pred_a, pred_b) if a != t and b == t)
    b10 = sum(1 for t, a, b in zip(truth, pred_a, pred_b) if a == t and b != t)
    if b01 + b10 == 0:
        return {"b01": b01, "b10": b10, "chi2": 0.0, "p": 1.0}
    chi2 = (abs(b01 - b10) - 1) ** 2 / (b01 + b10)
    p = math.erfc(math.sqrt(chi2 / 2.0))
    return {"b01": b01, "b10": b10, "chi2": chi2, "p": p}


def paired_delta_bootstrap(
    truth: Sequence[str], pred_a: Sequence[str], pred_b: Sequence[str],
    metric: str = "accuracy", n_boot: int = 1000, seed: int = 2026,
) -> dict:
    """Bootstrap CI for metric(a) - metric(b) over paired samples."""
    n = len(truth)
    rng = random.Random(seed)
    diffs = []
    for _ in range(n_boot):
        idx = [rng.randrange(n) for _ in range(n)]
        t = [truth[j] for j in idx]
        a = [pred_a[j] for j in idx]
        b = [pred_b[j] for j in idx]
        ma = metrics(t, a)[metric]
        mb = metrics(t, b)[metric]
        if ma is not None and mb is not None:
            diffs.append(ma - mb)
    diffs.sort()
    return {
        "delta": (metrics(truth, pred_a)[metric] or 0.0) - (metrics(truth, pred_b)[metric] or 0.0),
        "lo": diffs[int(0.025 * (len(diffs) - 1))] if diffs else None,
        "hi": diffs[int(0.975 * (len(diffs) - 1))] if diffs else None,
    }


# ---------------------------------------------------------------------------------
# 1) Existing predictions: CIs, significance, cost sensitivity
# ---------------------------------------------------------------------------------


def load_predictions(path: Path) -> dict[str, dict[str, list[dict]]]:
    data: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    with open(path, "r", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            data[row["scenario"]][row["algorithm"]].append(row)
    for scenario in data:
        for alg in data[scenario]:
            data[scenario][alg].sort(key=lambda r: (int(r["test_seed"]), int(r["sample_id"])))
    return data


def analysis_main(preds: dict) -> dict:
    main = "noise_0.15"
    methods = list(ALGORITHMS)
    out: dict[str, Any] = {}
    main_ci, paired, conf_rows = [], [], []

    truth = [r["truth"] for r in preds[main]["rule"]]
    pred_by_alg = {a: [r["prediction"] for r in preds[main][a]] for a in methods}
    # sanity: identical pairing across algorithms
    for a in methods:
        assert [r["truth"] for r in preds[main][a]] == truth
        assert [r["sample_id"] for r in preds[main][a]] == [r["sample_id"] for r in preds[main]["rule"]]

    for a in methods:
        p = pred_by_alg[a]
        met = metrics(truth, p)
        ci = bootstrap_metrics(truth, p, seed=SEED)
        row = {
            "algorithm": a,
            "name": ALGORITHMS[a],
            "accuracy": met["accuracy"], "accuracy_lo": ci["accuracy"]["lo"], "accuracy_hi": ci["accuracy"]["hi"],
            "macro_f1": met["macro_f1"], "macro_f1_lo": ci["macro_f1"]["lo"], "macro_f1_hi": ci["macro_f1"]["hi"],
            "dangerous_miss_rate": met["dangerous_miss_rate"],
            "dangerous_miss_rate_lo": ci["dangerous_miss_rate"]["lo"],
            "dangerous_miss_rate_hi": ci["dangerous_miss_rate"]["hi"],
            "false_brake_rate": met["false_brake_rate"],
            "false_brake_rate_lo": ci["false_brake_rate"]["lo"],
            "false_brake_rate_hi": ci["false_brake_rate"]["hi"],
            "n": met["n"],
        }
        main_ci.append(row)
        cm = confusion(truth, p)
        for i, t in enumerate(LABELS):
            for j, pr in enumerate(LABELS):
                conf_rows.append({"algorithm": a, "truth": t, "pred": pr, "count": cm[i][j]})

    for a in methods:
        if a == "hybrid":
            continue
        mac = mcnemar(truth, pred_by_alg[a], pred_by_alg["hybrid"])
        da = paired_delta_bootstrap(truth, pred_by_alg[a], pred_by_alg["hybrid"], "accuracy", seed=SEED + 1)
        dm = paired_delta_bootstrap(truth, pred_by_alg[a], pred_by_alg["hybrid"], "dangerous_miss_rate", seed=SEED + 2)
        mrule = mcnemar(truth, pred_by_alg[a], pred_by_alg["rule"])
        paired.append({
            "algorithm": a, "name": ALGORITHMS[a],
            "delta_accuracy_vs_hybrid": da["delta"], "delta_accuracy_lo": da["lo"], "delta_accuracy_hi": da["hi"],
            "delta_miss_vs_hybrid": dm["delta"], "delta_miss_lo": dm["lo"], "delta_miss_hi": dm["hi"],
            "mcnemar_vs_hybrid_b01": mac["b01"], "mcnemar_vs_hybrid_b10": mac["b10"],
            "mcnemar_vs_hybrid_chi2": mac["chi2"], "mcnemar_vs_hybrid_p": mac["p"],
            "mcnemar_vs_rule_b01": mrule["b01"], "mcnemar_vs_rule_b10": mrule["b10"],
            "mcnemar_vs_rule_chi2": mrule["chi2"], "mcnemar_vs_rule_p": mrule["p"],
        })

    # Cost-sensitive analysis: expected cost per 1000 samples.
    # C_M: danger misclassified (danger -> safe or caution); C_F: safe -> danger;
    # C_O: any other error.
    scenarios = ["noise_0.15", "noise_0.4", "conflict_30pct", "missing_25pct"]
    cost_rows = []
    for sc in scenarios:
        t = [r["truth"] for r in preds[sc]["rule"]]
        for a in methods:
            p = [r["prediction"] for r in preds[sc][a]]
            cm = confusion(t, p)
            n = len(t)
            miss_n = cm[2][0] + cm[2][1]
            fb_n = cm[0][2]
            total_err = sum(sum(row) for row in cm) - sum(cm[i][i] for i in range(3))
            other_n = total_err - miss_n - fb_n
            for c_m in (2, 5, 10, 20):
                c_f, c_o = 1.0, 0.2
                cost = (c_m * miss_n + c_f * fb_n + c_o * other_n) / n * 1000.0
                cost_rows.append({
                    "scenario": sc, "algorithm": a, "C_M": c_m, "C_F": c_f, "C_O": c_o,
                    "miss_count": miss_n, "false_brake_count": fb_n, "other_error_count": other_n,
                    "cost_per_1000": round(cost, 3),
                })

    # Break-even C_M where hybrid equals rule on the main condition.
    t = truth
    cm_r = confusion(t, pred_by_alg["rule"])
    cm_h = confusion(t, pred_by_alg["hybrid"])
    def counts(cm):
        miss = cm[2][0] + cm[2][1]
        fb = cm[0][2]
        err = sum(sum(row) for row in cm) - sum(cm[i][i] for i in range(3))
        return miss, fb, err - miss - fb
    mr, fr, orr = counts(cm_r)
    mh, fh, oh = counts(cm_h)
    denom = (mr - mh)
    breakeven = None
    if denom != 0:
        breakeven = (1.0 * (fh - fr) + 0.2 * (oh - orr)) / denom
    out.update({
        "main_ci": main_ci,
        "paired": paired,
        "confusions": conf_rows,
        "cost": cost_rows,
        "breakeven_C_M_hybrid_vs_rule": breakeven,
        "breakeven_counts": {"rule": [mr, fr, orr], "hybrid": [mh, fh, oh]},
    })
    return out


# ---------------------------------------------------------------------------------
# 2) Calibration and selective abstention (regenerated validation/test sets)
# ---------------------------------------------------------------------------------


def softmax_T(probs: dict, T: float) -> dict:
    logs = {k: math.log(max(probs[k], 1e-12)) / T for k in LABELS}
    m = max(logs.values())
    ex = {k: math.exp(v - m) for k, v in logs.items()}
    s = sum(ex.values())
    return {k: v / s for k, v in ex.items()}


def nll(probs_list: list[dict], truth: Sequence[str]) -> float:
    return -statistics.mean(math.log(max(p[t], 1e-12)) for p, t in zip(probs_list, truth))


def brier(probs_list: list[dict], truth: Sequence[str]) -> float:
    total = 0.0
    for p, t in zip(probs_list, truth):
        total += sum((p[k] - (1.0 if k == t else 0.0)) ** 2 for k in LABELS)
    return total / len(probs_list)


def ece(confs: Sequence[float], correct: Sequence[int], n_bins: int = 10) -> float:
    n = len(confs)
    total = 0.0
    for b in range(n_bins):
        lo, hi = b / n_bins, (b + 1) / n_bins
        idx = [i for i, c in enumerate(confs) if (lo <= c < hi) or (b == n_bins - 1 and c == hi)]
        if not idx:
            continue
        conf = sum(confs[i] for i in idx) / len(idx)
        acc = sum(correct[i] for i in idx) / len(idx)
        total += len(idx) / n * abs(acc - conf)
    return total


def reliability(confs: Sequence[float], correct: Sequence[int], n_bins: int = 10) -> list[dict]:
    rows = []
    for b in range(n_bins):
        lo, hi = b / n_bins, (b + 1) / n_bins
        idx = [i for i, c in enumerate(confs) if (lo <= c < hi) or (b == n_bins - 1 and c == hi)]
        rows.append({
            "bin": b, "lo": round(lo, 2), "hi": round(hi, 2), "n": len(idx),
            "confidence": round(sum(confs[i] for i in idx) / len(idx), 4) if idx else None,
            "accuracy": round(sum(correct[i] for i in idx) / len(idx), 4) if idx else None,
        })
    return rows


def fit_temperature(probs: list[dict], truth: Sequence[str]) -> float:
    best_t, best = 1.0, float("inf")
    for i in range(0, 121):
        t = 0.2 * (1.04 ** i)  # ~0.2 .. 10.5
        if t > 12:
            break
        val = nll([softmax_T(p, t) for p in probs], truth)
        if val < best - 1e-12:
            best, best_t = val, t
    return best_t


def risk_at(confs: Sequence[float], correct: Sequence[int], truth: Sequence[str], coverage: float) -> dict:
    n = len(confs)
    k = max(1, minimal_int(coverage * n))
    order = sorted(range(n), key=lambda i: -confs[i])[:k]
    err = 1.0 - sum(correct[i] for i in order) / k
    correct_set = {j for j in order if correct[j]}
    danger_idx = [i for i in order if truth[i] == "danger"]
    miss = (
        sum(1 for i in danger_idx if i not in correct_set) / len(danger_idx)
        if danger_idx else None
    )
    safe_idx = [i for i in order if truth[i] == "safe"]
    fb = (
        sum(1 for i in safe_idx if i not in correct_set) / len(safe_idx)
        if safe_idx else None
    )
    return {"coverage": k / n, "risk": err, "danger_miss": miss, "false_brake": fb}


def minimal_int(x: float) -> int:
    k = math.ceil(x)
    return max(1, k)


def calibration_analysis() -> dict:
    plan = seed_plan(SEED)
    methods = ["bayes_manual", "bayes_learned", "ds", "ds_discounted", "hybrid"]
    val_probs: dict[str, list[dict]] = {m: [] for m in methods}
    val_truth: list[str] = []
    test_probs: dict[str, list[dict]] = {m: [] for m in methods}
    test_truth: list[str] = []
    stress_probs: dict[str, dict[str, list[dict]]] = {}
    stress_truth: dict[str, list[str]] = {}
    models = []

    for rep in plan:
        training = generate_dataset(N_TRAIN, rep["train"], **TRAIN_CORRUPTION)
        validation = generate_dataset(N_VAL, rep["validation"], noise=NOISE, missing=MISSING, conflict=CONFLICT)
        model = train_model(training)
        models.append(model)
        for scene, label in validation:
            val_truth.append(label)
            val_probs["bayes_manual"].append(bayes_inference(scene)["probabilities"])
            val_probs["bayes_learned"].append(bayes_inference(scene, model=model)["probabilities"])
            val_probs["ds"].append(ds_inference(scene, optimized=False)["probabilities"])
            val_probs["ds_discounted"].append(ds_inference(scene, optimized=True)["probabilities"])
            val_probs["hybrid"].append(infer(scene, model)["methods"]["hybrid"]["probabilities"])
        test = generate_dataset(N_TEST, rep["test"], noise=NOISE, missing=MISSING, conflict=CONFLICT)
        for scene, label in test:
            test_truth.append(label)
            test_probs["bayes_manual"].append(bayes_inference(scene)["probabilities"])
            test_probs["bayes_learned"].append(bayes_inference(scene, model=model)["probabilities"])
            test_probs["ds"].append(ds_inference(scene, optimized=False)["probabilities"])
            test_probs["ds_discounted"].append(ds_inference(scene, optimized=True)["probabilities"])
            test_probs["hybrid"].append(infer(scene, model)["methods"]["hybrid"]["probabilities"])
        for sc_name, kw in (("noise_0.4", dict(noise=0.4, missing=MISSING, conflict=CONFLICT)),
                            ("conflict_30pct", dict(noise=NOISE, missing=MISSING, conflict=0.30))):
            stress_probs.setdefault(sc_name, {m: [] for m in methods})
            stress_truth.setdefault(sc_name, [])
            samples = generate_dataset(N_TEST, rep["test"], **kw)
            for scene, label in samples:
                stress_truth[sc_name].append(label)
                stress_probs[sc_name]["bayes_manual"].append(bayes_inference(scene)["probabilities"])
                stress_probs[sc_name]["bayes_learned"].append(bayes_inference(scene, model=model)["probabilities"])
                stress_probs[sc_name]["ds"].append(ds_inference(scene, optimized=False)["probabilities"])
                stress_probs[sc_name]["ds_discounted"].append(ds_inference(scene, optimized=True)["probabilities"])
                stress_probs[sc_name]["hybrid"].append(infer(scene, model)["methods"]["hybrid"]["probabilities"])

    def labels_of(probs: list[dict]) -> list[str]:
        # Conservative tie-break identical to engine._method
        return [max(reversed(LABELS), key=lambda k: p[k]) for p in probs]

    cal_rows, rel_rows, rc_rows, sel_rows = [], [], [], []
    taus: dict[str, dict[float, float]] = {}
    for m in methods:
        T = fit_temperature(val_probs[m], val_truth)
        val_q = [softmax_T(p, T) for p in val_probs[m]]
        test_q = [softmax_T(p, T) for p in test_probs[m]]
        val_lab = labels_of(val_q)
        test_lab = labels_of(test_q)
        val_conf = [max(q.values()) for q in val_q]
        test_conf = [max(q.values()) for q in test_q]
        val_corr = [1 if a == b else 0 for a, b in zip(val_truth, val_lab)]
        test_corr = [1 if a == b else 0 for a, b in zip(test_truth, test_lab)]
        raw_conf = [max(p.values()) for p in test_probs[m]]
        raw_lab = labels_of(test_probs[m])
        raw_corr = [1 if a == b else 0 for a, b in zip(test_truth, raw_lab)]

        cal_rows.append({
            "algorithm": m, "name": ALGORITHMS[m], "temperature": round(T, 4),
            "ece_raw": round(ece(raw_conf, raw_corr), 4),
            "ece_cal": round(ece(test_conf, test_corr), 4),
            "brier_raw": round(brier(test_probs[m], test_truth), 4),
            "brier_cal": round(brier(test_q, test_truth), 4),
            "nll_raw": round(nll(test_probs[m], test_truth), 4),
            "nll_cal": round(nll(test_q, test_truth), 4),
            "accuracy_raw": round(statistics.mean(raw_corr), 4),
            "accuracy_cal": round(statistics.mean(test_corr), 4),
            "mean_conf_raw": round(statistics.mean(raw_conf), 4),
            "mean_conf_cal": round(statistics.mean(test_conf), 4),
        })
        for b_raw, b_cal in zip(reliability(raw_conf, raw_corr), reliability(test_conf, test_corr)):
            rel_rows.append({"algorithm": m, "bin": b_raw["bin"], "lo": b_raw["lo"], "hi": b_raw["hi"],
                             "n": b_raw["n"], "conf_raw": b_raw["confidence"], "acc_raw": b_raw["accuracy"],
                             "conf_cal": b_cal["confidence"], "acc_cal": b_cal["accuracy"]})
        for cov in (1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3):
            rr = risk_at(raw_conf, raw_corr, test_truth, cov)
            rc = risk_at(test_conf, test_corr, test_truth, cov)
            rc_rows.append({
                "algorithm": m, "coverage": cov,
                "risk_raw": round(rr["risk"], 4), "risk_cal": round(rc["risk"], 4),
                "danger_miss_raw": None if rr["danger_miss"] is None else round(rr["danger_miss"], 4),
                "danger_miss_cal": None if rc["danger_miss"] is None else round(rc["danger_miss"], 4),
                "false_brake_raw": None if rr["false_brake"] is None else round(rr["false_brake"], 4),
                "false_brake_cal": None if rc["false_brake"] is None else round(rc["false_brake"], 4),
            })
        # thresholds on validation for target coverages
        order = sorted(range(len(val_conf)), key=lambda i: -val_conf[i])
        taus[m] = {}
        for target in (0.9, 0.8, 0.7):
            k = max(1, minimal_int(target * len(val_conf)))
            tau = val_conf[order[k - 1]]
            taus[m][target] = tau
            for split_name, truth_s, q_s, lab_s in (("test_main", test_truth, test_q, test_lab),
                                                    ("test_noise0.4", stress_truth["noise_0.4"], None, None),
                                                    ("test_conflict30", stress_truth["conflict_30pct"], None, None)):
                if q_s is None:
                    stress_key = {"test_noise0.4": "noise_0.4", "test_conflict30": "conflict_30pct"}[split_name]
                    q_s = [softmax_T(p, T) for p in stress_probs[stress_key][m]]
                    lab_s = labels_of(q_s)
                conf_s = [max(q.values()) for q in q_s]
                ans = [i for i, c in enumerate(conf_s) if c >= tau]
                acc = sum(1 for i in ans if lab_s[i] == truth_s[i]) / len(ans) if ans else None
                risk = None if acc is None else 1 - acc
                danger_idx = [i for i, t in enumerate(truth_s) if t == "danger"]
                danger_ans = [i for i in danger_idx if i in set(ans)]
                danger_miss = (
                    sum(1 for i in danger_ans if lab_s[i] != "danger") / len(danger_ans)
                    if danger_ans else None
                )
                safe_idx = [i for i, t in enumerate(truth_s) if t == "safe"]
                safe_ans = [i for i in safe_idx if i in set(ans)]
                fb = sum(1 for i in safe_ans if lab_s[i] == "danger") / len(safe_ans) if safe_ans else None
                abstain = {lab: 1 - (sum(1 for i, t in enumerate(truth_s) if t == lab and i in set(ans)) / max(1, sum(1 for t in truth_s if t == lab))) for lab in LABELS}
                sel_rows.append({
                    "algorithm": m, "target_coverage": target, "tau": round(tau, 4), "split": split_name,
                    "coverage": round(len(ans) / len(truth_s), 4),
                    "accuracy_answered": None if acc is None else round(acc, 4),
                    "risk_answered": None if risk is None else round(risk, 4),
                    "danger_miss_answered": None if danger_miss is None else round(danger_miss, 4),
                    "false_brake_answered": None if fb is None else round(fb, 4),
                    "abstain_safe": round(abstain["safe"], 4),
                    "abstain_caution": round(abstain["caution"], 4),
                    "abstain_danger": round(abstain["danger"], 4),
                })

    return {
        "calibration": cal_rows,
        "reliability": rel_rows,
        "risk_coverage": rc_rows,
        "selective": sel_rows,
        "taus": taus,
    }


# ---------------------------------------------------------------------------------
# 3) Hybrid ablation and weight sensitivity
# ---------------------------------------------------------------------------------


def hybrid_variant(scene: dict, model: dict, w_rule: float = 0.20, ds_factor: float = 0.35,
                   hard: bool = True, rule_opinion: bool = True) -> dict:
    """Replication of engine.infer's hybrid with configurable ablation settings."""
    rules = rule_inference(scene)
    bayes = bayes_inference(scene, model=model)
    ds = ds_inference(scene, optimized=True)
    ds_weight = ds_factor * (1 - ds["details"]["ignorance"])
    if rule_opinion:
        w_r = w_rule
        w_b = 1.0 - w_r - ds_weight
    else:
        w_r = 0.0
        w_b = 1.0 - ds_weight
    if w_b < 0:
        raise ValueError("opinion weights sum to more than one")
    probs = {k: w_r * rules["probabilities"][k] + w_b * bayes["probabilities"][k] + ds_weight * ds["probabilities"][k]
             for k in LABELS}
    f = features(scene)
    hard_flag = f["hard_pedestrian"] or f["hard_red_light"]
    if hard and hard_flag:
        probs = {"safe": 0.0, "caution": 0.0, "danger": 1.0}
    label = max(reversed(LABELS), key=lambda k: probs[k])
    return {"label": label, "probabilities": probs, "hard": bool(hard and hard_flag), "weights": (w_r, w_b, ds_weight)}


def hybrid_analysis() -> dict:
    plan = seed_plan(SEED)
    models, tests = [], []
    for rep in plan:
        training = generate_dataset(N_TRAIN, rep["train"], **TRAIN_CORRUPTION)
        model = train_model(training)
        models.append(model)
        tests.append({
            "main": generate_dataset(N_TEST, rep["test"], noise=NOISE, missing=MISSING, conflict=CONFLICT),
            "noise_0.4": generate_dataset(N_TEST, rep["test"], noise=0.4, missing=MISSING, conflict=CONFLICT),
            "conflict_30pct": generate_dataset(N_TEST, rep["test"], noise=NOISE, missing=MISSING, conflict=0.30),
            "missing_25pct": generate_dataset(N_TEST, rep["test"], noise=NOISE, missing=0.25, conflict=CONFLICT),
        })

    # Verify the variant equals engine.infer at default settings.
    probe = tests[0]["main"][:80]
    for scene, _ in probe:
        ref = infer(scene, models[0])["methods"]["hybrid"]
        got = hybrid_variant(scene, models[0])
        assert ref["label"] == got["label"], (ref["label"], got["label"])
        for k in LABELS:
            assert abs(ref["probabilities"][k] - got["probabilities"][k]) < 1e-9

    def eval_variant(fn: Callable[[dict, dict], dict]) -> dict[str, dict]:
        out = {}
        for sc in tests[0].keys():
            truth, pred = [], []
            for model, sets in zip(models, tests):
                for scene, label in sets[sc]:
                    truth.append(label)
                    pred.append(fn(scene, model)["label"])
            met = metrics(truth, pred)
            out[sc] = met
        return out

    ablation_specs = {
        "full_hybrid": lambda s, m: hybrid_variant(s, m),
        "no_hard_override": lambda s, m: hybrid_variant(s, m, hard=False),
        "soft_only_no_rule": lambda s, m: hybrid_variant(s, m, hard=False, rule_opinion=False),
        "hard_plus_bayes_ds_0.05": lambda s, m: hybrid_variant(s, m, w_rule=0.05),
    }
    ablation_rows = []
    for name, fn in ablation_specs.items():
        res = eval_variant(fn)
        for sc, met in res.items():
            ablation_rows.append({"variant": name, "scenario": sc, **{k: (None if v is None else round(v, 4)) for k, v in met.items()}})

    # hard rescue count on main: hard flag true but soft (no hard) would not pick danger
    rescue = {"hard_flagged": 0, "rescued_to_danger": 0, "hard_flagged_danger": 0}
    for model, samples in zip(models, [s["main"] for s in tests]):
        for scene, label in samples:
            h = hybrid_variant(scene, model, hard=True)
            nh = hybrid_variant(scene, model, hard=False)
            if h["hard"]:
                rescue["hard_flagged"] += 1
                if label == "danger":
                    rescue["hard_flagged_danger"] += 1
                if h["label"] == "danger" and nh["label"] != "danger":
                    rescue["rescued_to_danger"] += 1

    weight_rows = []
    for w_rule in (0.05, 0.10, 0.20, 0.30, 0.40):
        res = eval_variant(lambda s, m, w=w_rule: hybrid_variant(s, m, w_rule=w))
        for sc in ("main", "noise_0.4", "conflict_30pct"):
            met = res[sc]
            weight_rows.append({"parameter": "w_rule", "value": w_rule, "scenario": sc,
                                **{k: (None if v is None else round(v, 4)) for k, v in met.items()}})
    for ds_factor in (0.15, 0.25, 0.35, 0.50):
        res = eval_variant(lambda s, m, d=ds_factor: hybrid_variant(s, m, ds_factor=d))
        for sc in ("main", "noise_0.4", "conflict_30pct"):
            met = res[sc]
            weight_rows.append({"parameter": "ds_factor", "value": ds_factor, "scenario": sc,
                                **{k: (None if v is None else round(v, 4)) for k, v in met.items()}})

    return {"ablation": ablation_rows, "weight_sensitivity": weight_rows, "hard_rescue": rescue}


# ---------------------------------------------------------------------------------
# 4) Class-prior distribution shift
# ---------------------------------------------------------------------------------


def distribution_shift() -> dict:
    plan = seed_plan(SEED)
    models = []
    for rep in plan:
        training = generate_dataset(N_TRAIN, rep["train"], **TRAIN_CORRUPTION)
        models.append(train_model(training))

    # Large pool from independent seeds; only the class prevalence is reweighted.
    pool = []
    for offset in range(3):
        pool.extend(generate_dataset(15000, 880000 + offset, noise=NOISE, missing=MISSING, conflict=CONFLICT))
    buckets = defaultdict(list)
    for scene, label in pool:
        buckets[label].append((scene, label))
    # Shuffle each bucket deterministically before sampling.
    for label in LABELS:
        random.Random(990000 + LABELS.index(label)).shuffle(buckets[label])

    priors = {
        "原始分布 (19/54/27)": (0.19, 0.54, 0.27),
        "安全主导 (55/30/15)": (0.55, 0.30, 0.15),
        "危险主导 (15/35/50)": (0.15, 0.35, 0.50),
    }
    rows = []
    for cond_idx, (cond, probs) in enumerate(priors.items()):
        n_total = 1800
        counts = [int(round(probs[0] * n_total)), int(round(probs[1] * n_total))]
        counts.append(n_total - counts[0] - counts[1])
        chosen = []
        for label, cnt in zip(LABELS, counts):
            chosen.extend(buckets[label][:cnt])
        # A fresh deterministic permutation for this condition.
        rng = random.Random(770000 + cond_idx)
        rng.shuffle(chosen)
        # Split into three blocks of 600 and pair with the three trained models.
        blocks = [chosen[i * 600:(i + 1) * 600] for i in range(3)]
        methods = {
            "rule": lambda s: rule_inference(s),
            "bayes_manual": lambda s: bayes_inference(s),
            "bayes_learned": lambda s, m=None: bayes_inference(s, model=m),
            "ds": lambda s: ds_inference(s, optimized=False),
            "ds_discounted": lambda s: ds_inference(s, optimized=True),
            "hybrid": lambda s, m=None: infer(s, m)["methods"]["hybrid"],
        }
        for alg, fn in methods.items():
            truth, pred = [], []
            for model, block in zip(models, blocks):
                for scene, label in block:
                    truth.append(label)
                    pred.append(fn(scene, model)["label"] if alg in ("bayes_learned", "hybrid") else fn(scene)["label"])
            met = metrics(truth, pred)
            rows.append({
                "condition": cond, "algorithm": alg, "name": ALGORITHMS[alg],
                "safe_n": counts[0], "caution_n": counts[1], "danger_n": counts[2],
                **{k: (None if met[k] is None else round(met[k], 4)) for k in
                   ("accuracy", "macro_f1", "dangerous_miss_rate", "false_brake_rate")},
            })
    pool_counts = {k: len(v) for k, v in buckets.items()}
    return {"rows": rows, "pool_counts": pool_counts}


# ---------------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------------


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-calibration", action="store_true")
    ap.add_argument("--skip-hybrid", action="store_true")
    ap.add_argument("--skip-shift", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    print("[1/4] Bootstrap CIs, McNemar tests and cost sensitivity ...", flush=True)
    preds = load_predictions(RESULTS / "per_sample_predictions.csv")
    main_res = analysis_main(preds)
    write_csv(OUT / "main_ci.csv", main_res["main_ci"])
    write_csv(OUT / "paired_tests.csv", main_res["paired"])
    write_csv(OUT / "confusions_main.csv", main_res["confusions"])
    write_csv(OUT / "cost_sensitivity.csv", main_res["cost"])

    cal_res = None
    if not args.skip_calibration:
        print("[2/4] Calibration, risk-coverage and selective abstention ...", flush=True)
        cal_res = calibration_analysis()
        write_csv(OUT / "calibration.csv", cal_res["calibration"])
        write_csv(OUT / "reliability.csv", cal_res["reliability"])
        write_csv(OUT / "risk_coverage.csv", cal_res["risk_coverage"])
        write_csv(OUT / "selective.csv", cal_res["selective"])

    hyb_res = None
    if not args.skip_hybrid:
        print("[3/4] Hybrid ablation and weight sensitivity ...", flush=True)
        hyb_res = hybrid_analysis()
        write_csv(OUT / "hybrid_ablation.csv", hyb_res["ablation"])
        write_csv(OUT / "weight_sensitivity.csv", hyb_res["weight_sensitivity"])

    shift_res = None
    if not args.skip_shift:
        print("[4/4] Class-prior distribution shift ...", flush=True)
        shift_res = distribution_shift()
        write_csv(OUT / "distribution_shift.csv", shift_res["rows"])

    summary = {
        "meta": {
            "description": "Final-paper extension analyses; regeneration uses the published seeds and splits.",
            "seed": SEED, "n_train": N_TRAIN, "n_validation": N_VAL, "n_test": N_TEST,
            "noise": NOISE, "missing": MISSING, "conflict": CONFLICT,
            "main_scenario": "noise_0.15 (missing 3%, conflict 5%)",
            "calibration_protocol": "temperature scaling fitted on validation (900 samples); thresholds on validation; evaluated on test (1800).",
        },
        "main": main_res,
        "calibration": cal_res,
        "hybrid": hyb_res,
        "shift": shift_res,
    }
    with open(OUT / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2, default=str)

    print("\nMain CIs (noise 0.15):")
    for r in main_res["main_ci"]:
        print(f"  {r['algorithm']:14s} acc={r['accuracy']:.4f} [{r['accuracy_lo']:.4f},{r['accuracy_hi']:.4f}] "
              f"miss={r['dangerous_miss_rate']:.4f} [{r['dangerous_miss_rate_lo']:.4f},{r['dangerous_miss_rate_hi']:.4f}] "
              f"fb={r['false_brake_rate']:.4f}")
    print(f"break-even C_M (hybrid vs rule) = {main_res['breakeven_C_M_hybrid_vs_rule']}")
    if cal_res:
        print("\nCalibration:")
        for r in cal_res["calibration"]:
            print(f"  {r['algorithm']:14s} T={r['temperature']:.3f} ECE {r['ece_raw']:.4f}->{r['ece_cal']:.4f} "
                  f"Brier {r['brier_raw']:.4f}->{r['brier_cal']:.4f} NLL {r['nll_raw']:.4f}->{r['nll_cal']:.4f}")
    if hyb_res:
        print("\nHybrid ablation (main / conflict30):")
        for r in hyb_res["ablation"]:
            if r["scenario"] in ("main", "conflict_30pct"):
                print(f"  {r['variant']:26s} {r['scenario']:15s} acc={r['accuracy']:.4f} miss={r['dangerous_miss_rate']} fb={r['false_brake_rate']}")
        print("hard rescue:", hyb_res["hard_rescue"])
    if shift_res:
        print("\nDistribution shift (accuracy / danger miss):")
        for r in shift_res["rows"]:
            print(f"  {r['condition']:22s} {r['algorithm']:14s} acc={r['accuracy']:.4f} miss={r['dangerous_miss_rate']}")


if __name__ == "__main__":
    main()
