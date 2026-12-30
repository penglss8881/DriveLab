"""Three transparent reasoning families on a declared synthetic driving policy.

This is educational simulation, not a controller for any physical vehicle.
The Bayesian graph is Y -> each categorical observation (naive Bayes).
Horn rules use ground unary predicates about ego; completeness is relative to
this finite positive Horn knowledge base, not arbitrary first-order logic.
"""
from collections import defaultdict, deque
import math
import random

LABELS = ("safe", "caution", "danger")
ACTIONS = {"safe": "cruise", "caution": "slow", "danger": "brake"}
ZH = {"safe": "安全巡航", "caution": "减速观察", "danger": "制动避险"}
DEFAULT_SCENE = {"speed": 50, "distance": 45, "lead_speed": 40,
                 "road": "dry", "visibility": "clear", "signal": "green",
                 "pedestrian": False, "camera_risk": 0.25, "radar_risk": 0.3,
                 "reliability": 0.85}
STATES = {"ttc_bin": ("imminent", "short", "long", "none"),
          "margin_bin": ("negative", "tight", "moderate", "wide"),
          "signal": ("green", "yellow", "red"), "pedestrian": ("no", "yes"),
          "road": ("dry", "wet", "ice"), "visibility": ("clear", "rain", "fog"),
          "camera_bin": ("low", "medium", "high"),
          "radar_bin": ("low", "medium", "high")}


def _clamp(x, lo, hi):
    return max(lo, min(hi, x))


def normalize_scene(scene):
    """Reject invalid categorical/non-finite values; clamp numeric UI ranges."""
    result = dict(DEFAULT_SCENE)
    result.update(scene)
    for key, lo, hi in (("speed", 0, 120), ("distance", 2, 150),
                        ("lead_speed", 0, 100), ("reliability", .35, 1),
                        ("camera_risk", 0, 1), ("radar_risk", 0, 1)):
        if key in ("camera_risk", "radar_risk") and result[key] is None:
            continue
        if isinstance(result[key], bool):
            raise ValueError(f"{key} 必须是有限数值")
        value = float(result[key])
        if not math.isfinite(value):
            raise ValueError(f"{key} 必须是有限数值")
        result[key] = _clamp(value, lo, hi)
    for key in ("road", "visibility", "signal"):
        if result[key] not in STATES[key]:
            raise ValueError(f"不支持的 {key}: {result[key]}")
    if not isinstance(result["pedestrian"], bool):
        raise ValueError("pedestrian 必须为布尔值")
    return {key: result[key] for key in DEFAULT_SCENE}


def features(scene):
    s = normalize_scene(scene)
    speed = s["speed"] / 3.6
    closing = max(0, (s["speed"] - s["lead_speed"]) / 3.6)
    mu = {"dry": .75, "wet": .45, "ice": .18}[s["road"]]
    stopping = 1.2 * speed + speed * speed / (2 * mu * 9.81)
    ttc = s["distance"] / closing if closing > 1e-12 else None
    margin = s["distance"] - stopping
    critical = max(4.0, stopping)
    hard_ped = s["pedestrian"] and s["distance"] <= max(stopping + 5, 15)
    hard_red = s["signal"] == "red" and s["distance"] <= stopping + 5
    imminent = ttc is not None and ttc < 2
    unsafe_gap = s["speed"] - s["lead_speed"] > 2 and s["distance"] <= critical
    short_ttc = ttc is not None and ttc < 4
    short_headway = speed > 0 and s["distance"] < 2 * speed
    evidence = {"ttc_bin": "none" if ttc is None else "imminent" if ttc < 2 else "short" if ttc < 4 else "long",
                "margin_bin": "negative" if margin <= 0 else "tight" if margin <= 10 else "moderate" if margin <= 30 else "wide",
                "signal": s["signal"], "pedestrian": "yes" if s["pedestrian"] else "no",
                "road": s["road"], "visibility": s["visibility"]}
    for source in ("camera", "radar"):
        x = s[source + "_risk"]
        evidence[source + "_bin"] = None if x is None else "low" if x < 1/3 else "medium" if x < 2/3 else "high"
    return {"ttc": ttc, "stopping_distance": stopping, "stopping_margin": margin,
            "closing_speed": closing * 3.6, "critical_distance": critical,
            "friction": mu, "hard_pedestrian": hard_ped, "hard_red_light": hard_red,
            "imminent": imminent, "unsafe_gap": unsafe_gap,
            "short_ttc": short_ttc, "short_headway": short_headway, "evidence": evidence}


def oracle(scene):
    """Clean latent label from the published teaching policy, before corruption."""
    s = normalize_scene(scene)
    f = features(s)
    if f["hard_pedestrian"] or f["hard_red_light"] or f["imminent"] or f["unsafe_gap"]:
        return "danger"
    if (f["short_ttc"] or f["short_headway"] or s["signal"] != "green"
            or s["pedestrian"] or s["road"] != "dry" or s["visibility"] != "clear"):
        return "caution"
    return "safe"


def _method(probabilities, trace, details, label=None):
    # Explicit order breaks ties conservatively.
    label = label or max(reversed(LABELS), key=lambda k: probabilities[k])
    return {"label": label, "action": ACTIONS[label],
            "risk": .5 * probabilities["caution"] + probabilities["danger"],
            "confidence": max(probabilities.values()), "probabilities": probabilities,
            "trace": trace, "details": details}


def _knowledge(scene, clutter=0):
    s, f = normalize_scene(scene), features(scene)
    facts = {"Vehicle(ego)", "Observed(ego)"}
    flags = {"PedestrianCritical": f["hard_pedestrian"], "RedCritical": f["hard_red_light"],
             "CollisionImminent": f["imminent"], "GapUnsafe": f["unsafe_gap"],
             "TTCShort": f["short_ttc"], "HeadwayShort": f["short_headway"],
             "SignalRestricted": s["signal"] != "green", "PedestrianPresent": s["pedestrian"],
             "RoadSlippery": s["road"] != "dry", "VisibilityPoor": s["visibility"] != "clear"}
    facts.update(k + "(ego)" for k, value in flags.items() if value)
    # A positive sensor-level assertion, computed from all explicitly observed flags.
    if not any(flags.values()):
        facts.add("ConditionsClear(ego)")
    rules = [
        ("R01", ("Vehicle(ego)", "Observed(ego)"), "Assessed(ego)", "车辆观测已完成"),
        ("R02", ("Assessed(ego)", "PedestrianCritical(ego)"), "HardStop(ego)", "行人在停车边界内，必须制动"),
        ("R03", ("Assessed(ego)", "RedCritical(ego)"), "HardStop(ego)", "红灯位于停车边界内，必须制动"),
        ("R04", ("CollisionImminent(ego)",), "CollisionRisk(ego)", "碰撞时间小于 2 秒"),
        ("R05", ("GapUnsafe(ego)",), "CollisionRisk(ego)", "正在逼近且距离低于停车边界"),
        ("R06", ("HardStop(ego)",), "Danger(ego)", "硬约束推导危险状态"),
        ("R07", ("Assessed(ego)", "CollisionRisk(ego)"), "Danger(ego)", "碰撞风险推导危险状态"),
        ("R08", ("TTCShort(ego)",), "Caution(ego)", "碰撞时间小于 4 秒"),
        ("R09", ("HeadwayShort(ego)",), "Caution(ego)", "车头时距小于 2 秒"),
        ("R10", ("SignalRestricted(ego)",), "Caution(ego)", "红灯或黄灯要求观察减速"),
        ("R11", ("PedestrianPresent(ego)",), "Caution(ego)", "检测到行人"),
        ("R12", ("RoadSlippery(ego)",), "LowGrip(ego)", "湿滑路面降低附着力"),
        ("R13", ("LowGrip(ego)",), "Caution(ego)", "低附着力要求降低速度"),
        ("R14", ("VisibilityPoor(ego)",), "Caution(ego)", "能见度不佳"),
        ("R15", ("Assessed(ego)", "ConditionsClear(ego)"), "Safe(ego)", "全部观测条件通过巡航判定"),
    ]
    for i in range(int(clutter)):
        rules.append((f"N{i:04d}", (f"Unused{i}(ego)",), f"Irrelevant{i}(ego)", "无关规则"))
    return facts, rules


def rule_inference(scene, optimized=True, clutter=0):
    """Least fixed point of a finite positive ground Horn knowledge base."""
    if not isinstance(clutter, int) or clutter < 0:
        raise ValueError("clutter 必须是非负整数")
    facts, rules = _knowledge(scene, clutter)
    initial = sorted(facts)
    fired, trace, order = set(), [], []
    iterations = rule_checks = fact_checks = 0
    if optimized:
        index = defaultdict(list)
        remaining = []
        for i, rule in enumerate(rules):
            remaining.append(len(rule[1]))
            for fact in rule[1]:
                index[fact].append(i)
        agenda = deque(sorted(facts))
        while agenda:
            fact = agenda.popleft()
            iterations += 1
            for i in index[fact]:
                rule_checks += 1
                fact_checks += 1
                remaining[i] -= 1
                if remaining[i] == 0:
                    rid, premises, conclusion, reason = rules[i]
                    fired.add(rid)
                    order.append(rid)
                    trace.append(f"{rid}: {' ∧ '.join(premises)} → {conclusion}；{reason}")
                    if conclusion not in facts:
                        facts.add(conclusion)
                        agenda.append(conclusion)
    else:
        while True:
            iterations += 1
            snapshot = set(facts)
            for rid, premises, conclusion, reason in rules:
                rule_checks += 1
                if rid in fired:
                    continue
                satisfied = True
                for premise in premises:
                    fact_checks += 1
                    if premise not in snapshot:
                        satisfied = False
                        break
                if satisfied:
                    fired.add(rid)
                    facts.add(conclusion)
                    order.append(rid)
                    trace.append(f"{rid}: {' ∧ '.join(premises)} → {conclusion}；{reason}")
            if facts == snapshot:
                break
    label = "danger" if "Danger(ego)" in facts else "caution" if "Caution(ego)" in facts else "safe"
    trace.insert(0, "初始事实：" + "，".join(initial))
    trace.append("到达最小不动点；多结论按 危险 > 谨慎 > 安全 选择动作：" + ZH[label])
    return _method({k: float(k == label) for k in LABELS}, trace,
                   {"engine": "agenda" if optimized else "naive", "iterations": iterations,
                    "iteration_unit": "agenda_fact_pop" if optimized else "full_scan_round",
                    "rule_checks": rule_checks, "fact_checks": fact_checks,
                    "facts": sorted(facts), "initial_facts": initial, "rule_order": order,
                    "rule_count": len(rules), "hard_constraint": "HardStop(ego)" in facts,
                    "probability_semantics": "one-hot decision encoding, not estimated probability"}, label)


def _expert_model():
    # Arrays follow STATES order. CPTs are declared teaching assumptions, not
    # statistical claims about real vehicles or accident rates.
    tables = {
        "ttc_bin": [[.01,.04,.45,.5],[.04,.26,.35,.35],[.42,.28,.19,.11]],
        "margin_bin": [[.03,.12,.3,.55],[.18,.35,.32,.15],[.68,.21,.08,.03]],
        "signal": [[.94,.04,.02],[.6,.24,.16],[.48,.14,.38]],
        "pedestrian": [[.99,.01],[.86,.14],[.58,.42]],
        "road": [[.85,.12,.03],[.43,.42,.15],[.33,.39,.28]],
        "visibility": [[.86,.10,.04],[.43,.35,.22],[.38,.33,.29]],
        "camera_bin": [[.82,.16,.02],[.23,.58,.19],[.04,.21,.75]],
        "radar_bin": [[.85,.13,.02],[.24,.57,.19],[.03,.20,.77]],
    }
    return {"version": 1, "kind": "expert", "sample_count": 0,
            "priors": {"safe": .45, "caution": .30, "danger": .25},
            "feature_states": {k: list(v) for k, v in STATES.items()},
            "cpt": {name: {label: dict(zip(STATES[name], table[i])) for i, label in enumerate(LABELS)}
                    for name, table in tables.items()}}


def train_model(samples, alpha=1.0):
    """MLE CPTs with Laplace smoothing; sensor nulls omitted from denominators."""
    if not math.isfinite(alpha) or alpha <= 0:
        raise ValueError("alpha 必须大于 0")
    counts = {label: 0 for label in LABELS}
    cpt_counts = {name: {label: {state: alpha for state in states} for label in LABELS}
                  for name, states in STATES.items()}
    n = 0
    for scene, label in samples:
        if label not in LABELS:
            raise ValueError("训练标签须为 safe/caution/danger")
        n += 1
        counts[label] += 1
        for name, state in features(scene)["evidence"].items():
            if state is not None:
                cpt_counts[name][label][state] += 1
    if n == 0:
        raise ValueError("训练集不能为空")
    return {"version": 1, "kind": "fitted", "sample_count": n, "alpha": alpha,
            "feature_states": {k: list(v) for k, v in STATES.items()},
            "priors": {label: (counts[label] + alpha) / (n + 3 * alpha) for label in LABELS},
            "cpt": {name: {label: {state: value / sum(values.values()) for state, value in values.items()}
                           for label, values in classes.items()} for name, classes in cpt_counts.items()}}


def bayes_inference(scene, model=None):
    model = model or _expert_model()
    evidence = features(scene)["evidence"]
    logs = {label: math.log(max(1e-300, model["priors"][label])) for label in LABELS}
    trace = ["网络结构：决策类别 Y → 各离散观测；给定 Y 时假设观测条件独立。",
             "P(Y|E) ∝ P(Y) × ∏ P(Eᵢ|Y)，使用对数求和避免数值下溢。"]
    contributions = []
    for name, state in evidence.items():
        if state is None:
            trace.append(f"{name} 缺失：对其边缘化，不把缺失当作安全。")
            continue
        values = {}
        for label in LABELS:
            value = model["cpt"][name][label][state]
            logs[label] += math.log(max(value, 1e-300))
            values[label] = value
        contributions.append({"feature": name, "state": state, "likelihood": values})
        trace.append(f"观测 {name}={state}；条件似然 安全/谨慎/危险：" + "/".join(f"{values[k]:.3f}" for k in LABELS))
    largest = max(logs.values())
    weights = {k: math.exp(v - largest) for k, v in logs.items()}
    total = sum(weights.values())
    posterior = {k: value / total for k, value in weights.items()}
    trace.append("归一化后验：" + "，".join(f"{ZH[k]} {posterior[k]:.1%}" for k in LABELS))
    return _method(posterior, trace, {"model": model.get("kind", "fitted"),
                    "sample_count": model.get("sample_count", 0), "evidence": evidence,
                    "contributions": contributions, "log_scores": logs,
                    "assumption": "naive conditional independence; probabilities are not calibrated"})


def _sensor_mass(risk, reliability):
    if risk is None:
        return {"safe": 0., "caution": 0., "danger": 0., "theta": 1.}
    support = {"safe": max(0., 1 - 2 * risk), "caution": 1 - abs(2 * risk - 1),
               "danger": max(0., 2 * risk - 1)}
    # m(Theta)=0.15 even for an available undiscounted synthetic sensor.
    strength = .85 * reliability
    return {**{k: value * strength for k, value in support.items()}, "theta": 1 - strength}


def ds_inference(scene, optimized=True):
    s = normalize_scene(scene)
    camera_rel = s["reliability"] * {"clear": 1., "rain": .78, "fog": .55}[s["visibility"]] if optimized else 1.
    radar_rel = s["reliability"] if optimized else 1.
    a, b = _sensor_mass(s["camera_risk"], camera_rel), _sensor_mass(s["radar_risk"], radar_rel)
    conflict = sum(a[i] * b[j] for i in LABELS for j in LABELS if i != j)
    unnormalized = {k: a[k] * b[k] + a[k] * b["theta"] + a["theta"] * b[k] for k in LABELS}
    theta = a["theta"] * b["theta"]
    if optimized and conflict > .6:
        mass = {**unnormalized, "theta": theta + conflict}
        combination = "yager"
    else:
        denominator = 1 - conflict
        mass = {k: v / denominator for k, v in unnormalized.items()}
        mass["theta"] = theta / denominator
        combination = "dempster"
    posterior = {k: mass[k] + mass["theta"] / 3 for k in LABELS}
    trace = [f"相机风险观测：{s['camera_risk']}；雷达风险观测：{s['radar_risk']}。",
             f"来源可靠性折扣：相机 {camera_rel:.3f}，雷达 {radar_rel:.3f}。",
             "各传感器使用三角形单元素支持分配，并保留基础无知质量 0.15。",
             f"交叉相斥证据质量 K={conflict:.4f}。",
             "高冲突采用 Yager：将冲突质量转入 Θ。" if combination == "yager" else "使用 Dempster 归一化合成（除以 1−K）。",
             f"最终无知 m(Θ)={mass['theta']:.4f}；BetP(k)=m(k)+m(Θ)/3。"]
    return _method(posterior, trace, {"optimized": optimized, "conflict": conflict,
                    "ignorance": mass["theta"], "mass": mass, "combination": combination,
                    "source_reliabilities": {"camera": camera_rel, "radar": radar_rel},
                    "sources": {"camera": a, "radar": b}, "belief": {k: mass[k] for k in LABELS},
                    "plausibility": {k: mass[k] + mass["theta"] for k in LABELS}})


def infer(scene, model=None):
    s, f = normalize_scene(scene), features(scene)
    rules, bayes, ds = rule_inference(s), bayes_inference(s, model), ds_inference(s)
    # Explicit weighted opinion pool, not an independence-based Bayesian update:
    # both uncertainty methods share evidence, so no posterior multiplication.
    ds_weight = .35 * (1 - ds["details"]["ignorance"])
    weights = {"rules": .20, "bayes": .80 - ds_weight, "ds": ds_weight}
    probs = {k: sum(weights[m] * result["probabilities"][k] for m, result in
                    (("rules", rules), ("bayes", bayes), ("ds", ds))) for k in LABELS}
    hard = f["hard_pedestrian"] or f["hard_red_light"]
    trace = ["混合模型先提取正向规则结论，再对概率意见进行加权融合。",
             f"权重：规则 {weights['rules']:.3f}，贝叶斯 {weights['bayes']:.3f}，D-S {weights['ds']:.3f}。",
             "D-S 的无知越高，其权重越低；共享证据使用意见池，不重复进行独立性相乘。"]
    before = dict(probs)
    if hard:
        probs = {"safe": 0., "caution": 0., "danger": 1.}
        trace.append("触发已观测的近距行人/红灯硬约束，覆盖融合动作，执行制动。此处 1.0 是约束编码。")
    else:
        trace.append("未触发硬约束，采用融合结果；一般规则仅作为有限权重的意见。")
    hybrid = _method(probs, trace, {"weights": weights, "hard_constraint": hard,
                     "before_constraint": before, "fusion": "reliability-weighted linear opinion pool"})
    return {"scene": s, "features": f, "methods": {"rules": rules, "bayes": bayes, "ds": ds, "hybrid": hybrid},
            "decision": hybrid,
            "safety": "仅用于合成场景教学仿真；不是道路自动驾驶控制器。风险指数不等于事故概率。"}


def _latent_sensor_risk(s):
    """Continuous physical cues; never reads oracle labels or decision classes."""
    f = features(s)
    ttc = f["ttc"]
    collision_cue = 0. if ttc is None else 1 / (1 + math.exp(_clamp((ttc - 3) * 1.2, -50, 50)))
    gap_cue = 0. if f["closing_speed"] <= 2 else 1 / (1 + math.exp(_clamp((s["distance"] - f["stopping_distance"]) / 12, -50, 50)))
    camera_cue = max(collision_cue, gap_cue)
    if s["signal"] == "red":
        light_cue = 1 / (1 + math.exp(_clamp((s["distance"] - f["stopping_distance"] - 5) / 10, -50, 50)))
        camera_cue = max(camera_cue, light_cue)
    if s["pedestrian"]:
        camera_cue = max(camera_cue, 1 / (1 + math.exp((s["distance"] - max(f["stopping_distance"] + 5, 15)) / 10)))
    environment = .40 if s["road"] != "dry" or s["visibility"] != "clear" or s["signal"] == "yellow" else .08
    # Radar responds to obstacle kinematics and weak pedestrian returns, not traffic-light color.
    radar_cue = max(collision_cue, gap_cue, environment, .5 * camera_cue if s["pedestrian"] else 0)
    return max(environment, camera_cue), radar_cue


def generate_dataset(n, seed, noise=0.0, missing=0.0, conflict=0.0):
    """Paired latent scenes across corruption settings; no train/test sharing.

    `noise` is a dimensionless severity, not a misclassification probability.
    It scales Gaussian numeric errors and categorical corruption probabilities.
    `missing` independently drops each sensor; `conflict` flips one random sensor.
    """
    if not isinstance(n, int) or n < 0:
        raise ValueError("n 必须是非负整数")
    for value in (noise, missing, conflict):
        if not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError("noise/missing/conflict 须在 [0,1]")
    rng = random.Random(seed)
    out = []
    for i in range(n):
        speed = rng.uniform(10, 110)
        latent = {"speed": speed, "distance": rng.uniform(4, 145),
                  "lead_speed": _clamp(speed + rng.uniform(-50, 25), 0, 100),
                  "road": rng.choices(["dry", "wet", "ice"], [.65,.27,.08])[0],
                  "visibility": rng.choices(["clear", "rain", "fog"], [.70,.22,.08])[0],
                  "signal": rng.choices(["green", "yellow", "red"], [.75,.1,.15])[0],
                  "pedestrian": rng.random() < .14,
                  "camera_risk": 0., "radar_risk": 0., "reliability": rng.uniform(.65,1)}
        label = oracle(latent)
        cam, radar = _latent_sensor_risk(latent)
        latent.update(camera_risk=cam, radar_risk=radar)
        # Separate stream per sample makes all latent scenes identical for paired tests.
        obs_rng = random.Random(f"drive-lab:{seed}:{i}:observation")
        observed = dict(latent)
        for key, sigma in (("speed", 20), ("distance", 40), ("lead_speed", 20),
                           ("camera_risk", .8), ("radar_risk", .8)):
            observed[key] += noise * obs_rng.gauss(0, sigma)
        for key, states in (("road", STATES["road"]), ("visibility", STATES["visibility"]), ("signal", STATES["signal"])):
            flip, pick = obs_rng.random(), obs_rng.randrange(len(states))
            if flip < noise * .3:
                observed[key] = states[pick]
        if obs_rng.random() < noise * .2:
            observed["pedestrian"] = not observed["pedestrian"]
        conflict_draw, source = obs_rng.random(), obs_rng.choice(["camera_risk", "radar_risk"])
        if conflict_draw < conflict:
            observed[source] = 1 - _clamp(observed[source], 0, 1)
        for key in ("camera_risk", "radar_risk"):
            if obs_rng.random() < missing:
                observed[key] = None
        observed["reliability"] = max(.35, latent["reliability"] * (1 - .65 * noise))
        out.append((normalize_scene(observed), label))
    return out
