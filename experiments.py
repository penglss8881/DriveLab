"""Reproducible synthetic experiments for the autonomous-driving reasoning lab.

Only Python's standard library is required. Labels are created from clean latent
scenes by engine.generate_dataset, before any sensor corruption is applied.
Run ``python experiments.py`` to regenerate CSV, JSON and vector charts.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
import math
import platform
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from engine import (
    bayes_inference, ds_inference, generate_dataset, infer, rule_inference,
    train_model,
)

ROOT = Path(__file__).resolve().parent
LABELS = ("safe", "caution", "danger")
ALGORITHMS = {
    "rule": "确定性规则",
    "bayes_manual": "贝叶斯·专家参数",
    "bayes_learned": "贝叶斯·学习参数",
    "ds": "D-S·经典合成",
    "ds_discounted": "D-S·冲突修正",
    "hybrid": "混合推理",
}
COLORS = ["#c9924a", "#8c90dd", "#42b8dd", "#e4819d", "#6bc9a4", "#e7b456"]
METRICS = ("accuracy", "macro_f1", "dangerous_miss_rate", "false_brake_rate")


def metrics(truth: list[str], predictions: list[str]) -> dict[str, Any]:
    """Compute metrics without silently excluding an absent class from macro F1.

    Dangerous miss: clean danger predicted safe OR caution. False brake: clean
    safe predicted danger. Undefined rates are None instead of misleading zero.
    """
    if len(truth) != len(predictions) or not truth:
        raise ValueError("truth/predictions must be nonempty and equal in length")
    matrix = [[0] * len(LABELS) for _ in LABELS]
    indices = {label: i for i, label in enumerate(LABELS)}
    for actual, predicted in zip(truth, predictions):
        matrix[indices[actual]][indices[predicted]] += 1
    f1s = []
    for i in range(len(LABELS)):
        tp = matrix[i][i]
        fp = sum(row[i] for row in matrix) - tp
        fn = sum(matrix[i]) - tp
        denominator = 2 * tp + fp + fn
        f1s.append(2 * tp / denominator if denominator else 0.0)
    danger_count, safe_count = sum(matrix[2]), sum(matrix[0])
    return {
        "accuracy": sum(matrix[i][i] for i in range(3)) / len(truth),
        "macro_f1": statistics.mean(f1s),
        "dangerous_miss_rate": (matrix[2][0] + matrix[2][1]) / danger_count if danger_count else None,
        "false_brake_rate": matrix[0][2] / safe_count if safe_count else None,
        "n": len(truth),
        "class_counts": dict(zip(LABELS, [sum(row) for row in matrix])),
        "confusion_matrix": matrix,
    }


def _mean_std(values: list[float | None]) -> tuple[float | None, float | None]:
    actual = [v for v in values if v is not None]
    if not actual:
        return None, None
    return statistics.mean(actual), statistics.stdev(actual) if len(actual) > 1 else 0.0


def _methods(model: dict) -> dict[str, Callable]:
    return {
        "rule": lambda scene: rule_inference(scene, optimized=True),
        "bayes_manual": lambda scene: bayes_inference(scene),
        "bayes_learned": lambda scene: bayes_inference(scene, model=model),
        "ds": lambda scene: ds_inference(scene, optimized=False),
        "ds_discounted": lambda scene: ds_inference(scene, optimized=True),
        "hybrid": lambda scene: infer(scene, model=model)["methods"]["hybrid"],
    }


def _latency(method: Callable, scenes: list[dict], repeats: int = 5) -> dict:
    """Warm up, then measure five complete batches; reported unit is ms/sample."""
    selected = scenes[:min(48, len(scenes))]
    for scene in selected[:10]:
        method(scene)
    samples = []
    for _ in range(repeats):
        started = time.perf_counter_ns()
        for scene in selected:
            method(scene)
        samples.append((time.perf_counter_ns() - started) / 1_000_000 / len(selected))
    return {
        "latency_ms": statistics.mean(samples),
        "latency_repeat_std_ms": statistics.stdev(samples) if len(samples) > 1 else 0,
        "latency_repeats_ms": samples,
        "latency_batch_size": len(selected),
    }


def _evaluate(samples: list, methods: dict, scenario: str, seed: int,
              raw: list | None = None, measure_latency: bool = False) -> dict:
    truth = [item[1] for item in samples]
    result = {}
    for algorithm, method in methods.items():
        predictions = []
        for index, (scene, label) in enumerate(samples):
            prediction = method(scene)
            predictions.append(prediction["label"])
            if raw is not None:
                raw.append({
                    "scenario": scenario, "test_seed": seed, "sample_id": index,
                    "truth": label, "algorithm": algorithm,
                    "prediction": prediction["label"], "action": prediction["action"],
                    "confidence": prediction["confidence"],
                })
        result[algorithm] = metrics(truth, predictions)
        if measure_latency:
            result[algorithm].update(_latency(method, [x[0] for x in samples]))
    return result


def _aggregate(runs: list[dict], include_latency: bool = False) -> list[dict]:
    rows = []
    for algorithm, name in ALGORITHMS.items():
        row = {"algorithm": algorithm, "name": name, "replicates": len(runs)}
        for metric in METRICS:
            row[metric], row[metric + "_std"] = _mean_std([r[algorithm][metric] for r in runs])
        if include_latency:
            row["latency_ms"], row["latency_ms_std"] = _mean_std([r[algorithm]["latency_ms"] for r in runs])
            row["latency_repeat_std_ms"] = statistics.mean(r[algorithm]["latency_repeat_std_ms"] for r in runs)
        row["n"] = sum(r[algorithm]["n"] for r in runs)
        rows.append(row)
    return rows


def _confusions(runs: list[dict]) -> dict:
    return {
        algorithm: {
            "labels": list(LABELS), "row_axis": "true", "column_axis": "predicted",
            "matrix": [[sum(run[algorithm]["confusion_matrix"][i][j] for run in runs)
                        for j in range(3)] for i in range(3)],
        }
        for algorithm in ALGORITHMS
    }


def _seed_plan(seed: int, replicas: int = 3) -> list[dict]:
    # Non-overlapping integer offsets are deliberate and visible in the manifest.
    return [{"replicate": i, "train": seed + 10_000 + i * 101,
             "validation": seed + 20_000 + i * 101,
             "test": seed + 30_000 + i * 101} for i in range(replicas)]


def _label_digest(samples: list) -> str:
    return hashlib.sha256("|".join(label for _, label in samples).encode()).hexdigest()


def _rule_benchmark(samples: list) -> list[dict]:
    # Redundant, unreachable clauses expose the difference between full scans
    # and premise indexing. Check output equivalence before timing anything.
    scenes = [scene for scene, _ in samples[:36]]
    rows = []
    for clutter in (0, 50, 200, 500):
        counts = {"naive": [], "agenda": []}
        checks = {"naive": [], "agenda": []}
        facts = {"naive": [], "agenda": []}
        for scene in scenes:
            a = rule_inference(scene, optimized=False, clutter=clutter)
            b = rule_inference(scene, optimized=True, clutter=clutter)
            if a["label"] != b["label"] or a["action"] != b["action"]:
                raise AssertionError("Rule optimization changed a decision")
            if sorted(a["details"]["facts"]) != sorted(b["details"]["facts"]):
                raise AssertionError("Rule optimization changed the fixed point")
            for key, result in (("naive", a), ("agenda", b)):
                counts[key].append(result["details"]["iterations"])
                checks[key].append(result["details"]["rule_checks"])
                facts[key].append(result["details"].get("fact_checks", 0))
        row = {"clutter_rules": clutter, "samples": len(scenes), "equivalent": True,
               "naive_iteration_unit": "full_scan_round", "agenda_iteration_unit": "agenda_fact_pop",
               "naive_check_unit": "rule_visit", "agenda_check_unit": "indexed_premise_visit",
               "comparison_check_unit": "premise_lookup"}
        for key, optimized in (("naive", False), ("agenda", True)):
            timing = _latency(lambda scene, opt=optimized: rule_inference(scene, optimized=opt, clutter=clutter), scenes)
            row.update({key + "_iterations": statistics.mean(counts[key]),
                        key + "_rule_checks": statistics.mean(checks[key]),
                        key + "_fact_checks": statistics.mean(facts[key]),
                        key + "_latency_ms": timing["latency_ms"],
                        key + "_latency_std_ms": timing["latency_repeat_std_ms"]})
        row["speedup"] = row["naive_latency_ms"] / row["agenda_latency_ms"]
        # Compare the same primitive work in both engines: a premise lookup.
        # rule_checks are retained as engine-specific diagnostics only.
        row["premise_check_reduction"] = 1 - row["agenda_fact_checks"] / row["naive_fact_checks"]
        row["check_reduction"] = row["premise_check_reduction"]
        rows.append(row)
    return rows


def _sensitivity(models: list, training_sets: list, validation_sets: list) -> list[dict]:
    """Declared reliability sensitivity on VALIDATION sets only (no test tuning).

    Vary the observed source-reliability declaration, while holding the data and
    ground truth fixed. This measures parameter dependence, not recalibration.
    """
    records = []
    for reliability in (0.35, 0.5, 0.65, 0.8, 0.95, 1.0):
        runs = []
        for model, samples in zip(models, validation_sets):
            changed = [(dict(scene, reliability=reliability), label) for scene, label in samples]
            subset = {key: value for key, value in _methods(model).items() if key in ("ds", "ds_discounted", "hybrid")}
            runs.append(_evaluate(changed, subset, "validation_reliability", 0))
        for algorithm in ("ds", "ds_discounted", "hybrid"):
            row = {"parameter": "declared_reliability", "value": reliability,
                   "split": "validation", "algorithm": algorithm,
                   "name": ALGORITHMS[algorithm]}
            for metric in METRICS:
                row[metric], row[metric + "_std"] = _mean_std([run[algorithm][metric] for run in runs])
            records.append(row)
    for alpha in (0.01, 0.1, 1.0, 5.0, 20.0):
        runs = []
        for training, validation in zip(training_sets, validation_sets):
            model = train_model(training, alpha=alpha)
            predictions = [bayes_inference(scene, model=model)["label"] for scene, _ in validation]
            runs.append(metrics([label for _, label in validation], predictions))
        row = {"parameter": "laplace_alpha", "value": alpha, "split": "validation",
               "algorithm": "bayes_learned", "name": ALGORITHMS["bayes_learned"]}
        for metric in METRICS:
            row[metric], row[metric + "_std"] = _mean_std([run[metric] for run in runs])
        records.append(row)
    return records


def _run(n: int, seed: int, noise: float, raw: list | None = None) -> tuple[dict, dict]:
    if isinstance(n, bool) or not isinstance(n, int) or not 60 <= n <= 3000:
        raise ValueError("n 必须是 60–3000 的整数（每个测试种子的样本量）")
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed <= 2**31 - 1:
        raise ValueError("seed 必须是 0–2147483647 的整数")
    if not isinstance(noise, (float, int)) or isinstance(noise, bool) or not math.isfinite(noise) or not 0 <= noise <= 0.8:
        raise ValueError("noise 必须在 0–0.8 之间")
    started = time.perf_counter()
    plan = _seed_plan(seed)
    n_train, n_validation = max(2400, 4 * n), max(240, n // 2)
    noise_levels = sorted(set([0.0, 0.1, 0.2, 0.3, 0.4, float(noise)]))
    corruption = {"missing": 0.03, "conflict": 0.05}
    main_runs, validation_runs, clean_runs = [], [], []
    noise_runs = {level: [] for level in noise_levels}
    stress_runs = {"missing_25pct": [], "conflict_30pct": []}
    models, training_sets, validation_sets, manifests = [], [], [], []
    benchmark_samples = []
    for seeds in plan:
        training = generate_dataset(n_train, seeds["train"], noise=0.10, missing=0.03, conflict=0.04)
        validation = generate_dataset(n_validation, seeds["validation"], noise=0.15, **corruption)
        model = train_model(training)
        model["training_metadata"] = {"seed": seeds["train"], "split": "train",
                                      "noise": .10, "missing": .03, "conflict": .04}
        models.append(model)
        training_sets.append(training)
        validation_sets.append(validation)
        methods = _methods(model)
        validation_runs.append(_evaluate(validation, methods, "validation", seeds["validation"]))
        clean = generate_dataset(n, seeds["test"], noise=0, missing=0, conflict=0)
        clean_digest = _label_digest(clean)
        clean_runs.append(_evaluate(clean, methods, "clean", seeds["test"], raw))
        for level in noise_levels:
            samples = generate_dataset(n, seeds["test"], noise=level, **corruption)
            if _label_digest(samples) != clean_digest:
                raise AssertionError("Perturbation changed latent labels; paired-noise comparison invalid")
            primary = math.isclose(level, noise)
            results = _evaluate(samples, methods, "noise_" + str(level), seeds["test"], raw, measure_latency=primary)
            noise_runs[level].append(results)
            if primary:
                main_runs.append(results)
                if not benchmark_samples:
                    benchmark_samples = samples
        for scenario, missing, conflict in (("missing_25pct", .25, .05), ("conflict_30pct", .03, .30)):
            samples = generate_dataset(n, seeds["test"], noise=noise, missing=missing, conflict=conflict)
            if _label_digest(samples) != clean_digest:
                raise AssertionError("Missing/conflict perturbation changed latent labels")
            stress_runs[scenario].append(_evaluate(samples, methods, scenario, seeds["test"], raw))
        manifests.append({**seeds, "n_train": n_train, "n_validation": n_validation,
                          "n_test": n, "test_label_sha256": clean_digest,
                          "train_label_sha256": _label_digest(training),
                          "validation_label_sha256": _label_digest(validation),
                          "test_class_counts": metrics([v[1] for v in clean], [v[1] for v in clean])["class_counts"]})
    noise_curve = []
    for level in noise_levels:
        noise_curve.extend(dict(row, noise=level, **corruption) for row in _aggregate(noise_runs[level]))
    stress = []
    for scenario, runs in stress_runs.items():
        stress.extend(dict(row, scenario=scenario) for row in _aggregate(runs))
    result = {
        "schemaVersion": 1,
        "meta": {
            "title": "自动驾驶环境决策：可复现合成实验",
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "seed": seed, "seeds": [entry["test"] for entry in plan], "split_seeds": plan,
            "n_train": n_train, "n_validation": n_validation, "n_test": n,
            "replicates": len(plan), "noise": noise, "noise_levels": noise_levels,
            "missing": corruption["missing"], "conflict": corruption["conflict"],
            "sample_unit": "每个种子、每个实验条件的样本量；测试场景跨条件配对",
            "training_corruption": {"noise": .10, "missing": .03, "conflict": .04},
            "validation_corruption": {"noise": .15, **corruption},
            "model_selection": "固定训练配置；验证集仅作参数敏感性分析；不依据测试结果选参",
            "ui_model_training_seed": plan[0]["train"],
            "latency_protocol": "每方法预热10样本；最多48样本/批，重复5批；perf_counter_ns实测；包含该方法完整调用",
            "latency_hybrid_scope": "混合推理包含规则、贝叶斯、D-S及融合完整调用",
            "platform": platform.platform(), "python": platform.python_version(),
            "std_definition": "三个独立训练/验证/测试种子上的样本标准差（ddof=1）",
        },
        "summary": _aggregate(main_runs, include_latency=True),
        "clean_summary": _aggregate(clean_runs),
        "validation_summary": _aggregate(validation_runs),
        "noise_curve": noise_curve,
        "stress_tests": stress,
        "confusion_matrices": _confusions(main_runs),
        "rule_optimization": _rule_benchmark(benchmark_samples),
        "sensitivity": _sensitivity(models, training_sets, validation_sets),
        "manifest": manifests,
        "per_seed": [{"test_seed": plan[i]["test"], "methods": run} for i, run in enumerate(main_runs)],
        "metric_definitions": {
            "accuracy": "正确预测 / 全部样本",
            "macro_f1": "safe/caution/danger 三类F1等权平均；某类分母为0时该类F1=0",
            "dangerous_miss_rate": "真实 danger 被判为 safe 或 caution 的数量 / 真实 danger 数量；越低越好",
            "false_brake_rate": "真实 safe 被判为 danger 的数量 / 真实 safe 数量；越低越好",
            "undefined_rate": "分母为0时导出 null，而非0",
        },
        "caveats": [
            "仅为合成教学仿真，不代表道路测试或真实车辆安全性能，不连接车辆控制。",
            "真值政策与规则使用相同判据；无扰动下规则100%仅说明政策复现自洽，不能证明泛化优势。",
            "各算法证据集不同：规则使用物理/交通观测，贝叶斯使用物理/交通及传感器证据，D-S仅用两个风险传感器；差异不能完全归因于算法。",
            "噪声阶梯的noise=0仍保留3%传感器缺失与5%冲突；另列clean_summary才是三项扰动均为0的对照。",
            "仅覆盖单步纵向风险决策，无闭环车辆动力学、横向规划、多车博弈或感知数据集验证。",
            "传感器来自连续风险线索及独立扰动，不是真实传感器；合成分布限制外部有效性。",
            "概率、D-S的pignistic值与界面置信度未校准为实际事故概率。",
            "D-S证据可能因共享物理环境而相关；可靠度与冲突修正是可检验的启发式，并不保证更高准确率。",
            "混合方法保留行人/红灯硬约束，但不是所有规则的危险结论；应同时看漏判率与误刹率。",
            "延时受电脑负载影响；可复现的是数据、预测与统计口径，耗时不保证逐位一致。",
        ],
    }
    result["meta"]["elapsed_seconds"] = time.perf_counter() - started
    # The UI uses replicate 0's training model; it never sees the test labels.
    return result, models[0]


def run_experiments(n: int = 240, seed: int = 20261028, noise: float = 0.15) -> dict:
    """Local API entry point. Runs all methods on three independent seeds."""
    return _run(n=n, seed=seed, noise=noise)[0]


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def _write_json(path: Path, data: Any) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def _svg_base(title: str, subtitle: str, width: int = 1100, height: int = 600) -> list[str]:
    return [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
            '<rect width="100%" height="100%" fill="#111c29"/>',
            '<style>text{font-family:Microsoft YaHei,Arial,sans-serif;fill:#dbe6ef}.axis{stroke:#3b4e61;stroke-width:1}.grid{stroke:#26384a;stroke-width:1}</style>',
            f'<text x="50" y="44" font-size="24" font-weight="700">{html.escape(title)}</text>',
            f'<text x="50" y="72" font-size="13" fill="#9db0bf">{html.escape(subtitle)}</text>']


def _noise_chart(result: dict, path: Path) -> None:
    elements = _svg_base("噪声强度与决策准确率", "三组独立种子均值；竖线为±1样本标准差；固定缺失率3%、冲突率5%")
    x0, y0, w, h = 80, 120, 720, 370
    max_noise = max(result["meta"]["noise_levels"])
    for i in range(6):
        y = y0 + h * i / 5
        elements.extend([f'<path class="grid" d="M{x0},{y}H{x0+w}"/>',
                         f'<text x="{x0-12}" y="{y+5}" text-anchor="end" font-size="12">{100-i*20}%</text>'])
    for level in result["meta"]["noise_levels"]:
        x = x0 + w * level / max_noise
        elements.append(f'<text x="{x}" y="{y0+h+27}" text-anchor="middle" font-size="12">{level:.0%}</text>')
    elements.append(f'<path class="axis" d="M{x0},{y0}V{y0+h}H{x0+w}"/>')
    elements.append(f'<text x="{x0+w/2}" y="550" text-anchor="middle" font-size="14">观测噪声强度（非错误标签比例）</text>')
    for index, (algorithm, name) in enumerate(ALGORITHMS.items()):
        rows = sorted((r for r in result["noise_curve"] if r["algorithm"] == algorithm), key=lambda r: r["noise"])
        points = [(x0+w*r["noise"]/max_noise, y0+h*(1-r["accuracy"])) for r in rows]
        elements.append(f'<polyline fill="none" stroke="{COLORS[index]}" stroke-width="2.5" points="' + " ".join(f"{x:.2f},{y:.2f}" for x,y in points) + '"/>')
        for (x, y), row in zip(points, rows):
            e = h * row["accuracy_std"]
            elements.append(f'<path d="M{x:.2f},{y-e:.2f}V{y+e:.2f}M{x-4:.2f},{y-e:.2f}H{x+4:.2f}M{x-4:.2f},{y+e:.2f}H{x+4:.2f}" stroke="{COLORS[index]}" opacity=".65"/>')
            elements.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="3.5" fill="{COLORS[index]}"/>')
        ly = 148 + index * 42
        elements.extend([f'<path d="M835,{ly-5}h25" stroke="{COLORS[index]}" stroke-width="3"/>',
                         f'<text x="870" y="{ly}" font-size="14">{name}</text>'])
    elements.append('</svg>')
    path.write_text("\n".join(elements), encoding="utf-8")


def _bar_chart(result: dict, path: Path) -> None:
    elements = _svg_base("准确率与危险漏判率", f'主实验：噪声 {result["meta"]["noise"]:.0%}；准确率越高越好，危险漏判率越低越好')
    x0, y0, w, h = 80, 120, 940, 355
    for i in range(6):
        y = y0+h*i/5
        elements.extend([f'<path class="grid" d="M{x0},{y}H{x0+w}"/>', f'<text x="65" y="{y+4}" text-anchor="end" font-size="12">{100-i*20}%</text>'])
    for index, row in enumerate(result["summary"]):
        cx = x0 + (index+.5)*w/6
        for offset, key, color in ((-28, "accuracy", "#6bc9a4"), (8, "dangerous_miss_rate", "#e4819d")):
            value = row[key] or 0
            barh = value*h
            elements.extend([f'<rect x="{cx+offset}" y="{y0+h-barh}" width="27" height="{barh}" rx="3" fill="{color}"/>',
                             f'<text x="{cx+offset+13.5}" y="{y0+h-barh-8}" text-anchor="middle" font-size="12">{value:.1%}</text>'])
        elements.append(f'<text x="{cx}" y="510" text-anchor="middle" font-size="13">{row["name"]}</text>')
    elements.extend(['<rect x="390" y="552" width="16" height="12" fill="#6bc9a4"/><text x="414" y="563" font-size="13">准确率</text>', '<rect x="530" y="552" width="16" height="12" fill="#e4819d"/><text x="554" y="563" font-size="13">危险漏判率</text>', '</svg>'])
    path.write_text("\n".join(elements), encoding="utf-8")


def _report(result: dict) -> str:
    rows = {r["algorithm"]: r for r in result["summary"]}
    best = max(rows.values(), key=lambda r: r["accuracy"])
    fmt = lambda x: "未定义" if x is None else f"{x:.2%}"
    lines = ["# 可复现实验结果说明", "", "本目录由 `python experiments.py` 实际运行生成。全部结果来自合成教学数据，不是道路实测；未筛选种子来保证某种方法最优。", "", "## 复现实验", "", "```text", f'python experiments.py --n {result["meta"]["n_test"]} --seed {result["meta"]["seed"]} --noise {result["meta"]["noise"]}', "```", "", f'每个重复独立训练 {result["meta"]["n_train"]} 条、验证 {result["meta"]["n_validation"]} 条、每测试条件 {result["meta"]["n_test"]} 条；共3个种子。', "训练/验证/测试种子见 `experiment_manifest.json`。不同噪声条件保留同一潜在场景标签，通过 SHA-256 校验；噪声、缺失与冲突只改变观测。验证集用于可靠度与Laplace平滑系数敏感性分析，不使用测试集选参。", "", "## 主实验", "", f'观测噪声={result["meta"]["noise"]:.0%}，缺失率=3%，冲突率=5%；表中为三种子的均值±样本标准差。', "", "| 方法 | 准确率 | Macro F1 | 危险漏判率↓ | 误刹率↓ | 平均延时 ms |", "|---|---:|---:|---:|---:|---:|"]
    for row in result["summary"]:
        lines.append(f'| {row["name"]} | {fmt(row["accuracy"])} ± {fmt(row["accuracy_std"])} | {row["macro_f1"]:.4f} | {fmt(row["dangerous_miss_rate"])} | {fmt(row["false_brake_rate"])} | {row["latency_ms"]:.4f} |')
    lines.extend(["", f'本次准确率最高的是 **{best["name"]}（{fmt(best["accuracy"])}）**。',
                  f'学习参数相对专家参数的准确率变化为 {(rows["bayes_learned"]["accuracy"]-rows["bayes_manual"]["accuracy"])*100:+.2f} 个百分点；D-S修正相对经典合成变化为 {(rows["ds_discounted"]["accuracy"]-rows["ds"]["accuracy"])*100:+.2f} 个百分点。',
                  f'混合推理相对规则准确率变化为 {(rows["hybrid"]["accuracy"]-rows["rule"]["accuracy"])*100:+.2f} 个百分点，危险漏判率变化为 {(rows["hybrid"]["dangerous_miss_rate"]-rows["rule"]["dangerous_miss_rate"])*100:+.2f} 个百分点；应结合误刹率阅读，不能把保守决策直接等同更安全。',
                  "", "## 优化与负结果", "", "规则引擎在0/50/200/500条冗余规则下逐样本检查最终动作与全部推导事实完全一致；比较同单位的前提检查次数、迭代次数和实测耗时。rule_checks字段在两引擎中的粒度不同，仅作各自诊断，不用于下降比例计算。naive 的 iteration 是全表扫描轮数，agenda 的 iteration 是队列出队次数，语义不同，不应直接把这两个数解释为同一种迭代量。", "", "| 冗余规则 | naive前提检查 | agenda前提检查 | 同单位检查下降 | 实测加速比 |", "|---:|---:|---:|---:|---:|"])
    for row in result["rule_optimization"]:
        lines.append(f'| {row["clutter_rules"]} | {row["naive_fact_checks"]:.1f} | {row["agenda_fact_checks"]:.1f} | {row["premise_check_reduction"]:.1%} | {row["speedup"]:.2f}× |')
    lines.extend(["", "索引创建本身有成本，较小知识库未必更快；本实验保留实测结果，不隐去减速。混合方法同时执行多个算法，延时通常更高。D-S可靠度折扣增加无知质量，对噪声和冲突有效与否依赖观测质量，准确率不保证上升。", "", "## 数据与图表", "", "- `summary.csv`：主实验均值、种子间标准差及延时。", "- `per_sample_predictions.csv`：每条件、每种子、每样本、每算法的标签与决策，可独立重算统计。", "- `noise_curve.csv` / `noise_accuracy.svg`：噪声阶梯、均值±标准差。", "- `stress_tests.csv`：25%缺失和30%冲突的压力测试。", "- `parameter_sensitivity.csv`：固定验证集，分别改变声明可靠度与贝叶斯Laplace平滑系数α（仅训练集重新拟合）。", "- `rule_optimization.csv`：等价性、搜索检查和真实运行时间。", "- `accuracy_miss_rate.svg`：准确率/漏判率并排比较。", "- `experiment_manifest.json`：分割种子、样本规模、标签摘要与运行口径。", "- `experiments.json`：全部摘要、各种子指标、混淆矩阵与环境信息。", "", "## 指标和复杂度", "", "混淆矩阵的行是真值、列是预测，固定顺序 safe/caution/danger。危险漏判率=danger被判为safe或caution的比例；误刹率=safe被判为danger的比例。分母为0时返回null。Macro F1对三类等权，分母为0的类记0。", "", "朴素贝叶斯网络在K个类别、F项证据下单样本推理O(KF)，学习为O(NF)。有限正向规则扫描的上界受规则数、轮数和规则体长度影响；agenda使用事实到规则的索引，降低与新事实无关的规则检查，但构建索引仍有成本。一般D-S合成的焦元对数可随类别数指数增长；本项目只有3类且焦元稀疏，不应把教学规模下的延时外推至大规模证据框架。", "", "延时使用perf_counter_ns，预热10样本，最多48样本/批、重复5批；平均延时包括方法完整调用，混合方法包括三种组件。计时与预测评分分开，机器负载造成的微小波动不影响标签复现。", "", "## 限制", ""])
    lines.extend("- " + item for item in result["caveats"])
    lines.append("")
    return "\n".join(lines)


def export_results(result: dict, model: dict, raw: list, output: Path = ROOT / "results") -> None:
    output.mkdir(parents=True, exist_ok=True)
    data_dir = ROOT / "dist" / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    _write_json(output / "experiments.json", result)
    _write_json(data_dir / "experiments.json", result)
    _write_json(data_dir / "model.json", model)
    _write_json(output / "experiment_manifest.json", {"meta": result["meta"], "manifest": result["manifest"]})
    for name, rows in (("summary", result["summary"]), ("noise_curve", result["noise_curve"]),
                       ("stress_tests", result["stress_tests"]), ("parameter_sensitivity", result["sensitivity"]),
                       ("rule_optimization", result["rule_optimization"]), ("per_sample_predictions", raw)):
        _write_csv(output / (name + ".csv"), rows)
    confusion_rows = []
    for algorithm, block in result["confusion_matrices"].items():
        for index, row in enumerate(block["matrix"]):
            confusion_rows.append({"algorithm": algorithm, "true_label": LABELS[index], **dict(zip(LABELS, row))})
    _write_csv(output / "confusion_matrices.csv", confusion_rows)
    _noise_chart(result, output / "noise_accuracy.svg")
    _bar_chart(result, output / "accuracy_miss_rate.svg")
    (output / "README.md").write_text(_report(result), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=600, help="每种子/每测试条件样本数（60–3000）")
    parser.add_argument("--seed", type=int, default=20261028)
    parser.add_argument("--noise", type=float, default=.15)
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    raw = []
    result, model = _run(args.n, args.seed, args.noise, raw)
    export_results(result, model, raw, args.output)
    print(json.dumps({"output": str(args.output), "n_test_per_seed": args.n,
                      "replicates": 3, "prediction_rows": len(raw),
                      "elapsed_seconds": result["meta"]["elapsed_seconds"],
                      "summary": result["summary"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
