# Drive Reasoning Lab engine contract

Python exports from `engine`: `normalize_scene`, `features`, `oracle`, `infer`,
`rule_inference`, `bayes_inference`, `ds_inference`, `train_model`, `generate_dataset`.
The ES module `engine/browser_engine.js` exports the matching inference API.

## Scene
`speed` km/h [0,120], `distance` m [2,150], `lead_speed` km/h [0,100],
`road`: dry/wet/ice; `visibility`: clear/rain/fog; `signal`: green/yellow/red;
`pedestrian`: boolean; `camera_risk` and `radar_risk`: [0,1] or null;
`reliability`: [0.35,1]. Missing keys have documented safe demonstration defaults;
explicit null sensor values are retained as unavailable observations.

## Results
`infer(scene, model=None)` returns `{scene,features,methods,decision,safety}`.
`methods` keys: `rules`, `bayes`, `ds`, `hybrid`.
Every method returns:
```
{label: 'safe'|'caution'|'danger', action: 'cruise'|'slow'|'brake',
 risk: number, confidence: number,
 probabilities: {safe:number,caution:number,danger:number},
 trace: string[], details: object}
```
`risk = 0.5 * P(caution) + P(danger)` is a display index, not accident probability.
`confidence` is the maximum model probability, not empirically calibrated certainty.
Rule probabilities are one-hot decision encodings, not estimated probabilities.
Features include `ttc` (seconds or null if not approaching), `stopping_distance`,
`stopping_margin`, `closing_speed`, `critical_distance`, and categorical `evidence`.
`decision` is the hybrid result. `safety` states that this is a synthetic teaching simulation.

`rule_inference(scene, optimized=True, clutter=0)` reports `details.engine`, `iterations`,
`rule_checks`, `fact_checks`, `facts`, `rule_order`; optimized uses agenda indexing;
false uses repeated complete rule scans. Both compute the same least fixed point.
`clutter` adds irrelevant rules with absent premises. `iterations` has different
units (`iteration_unit`): complete scans vs agenda fact removals; do not directly
compare these two counts as equivalent work. Compare `rule_checks`, `fact_checks`,
and wall-clock timings including indexing. `train_model(samples, alpha=1.0)` accepts
positive Laplace smoothing strength.
`bayes_inference(scene, model=None)` uses expert CPTs without a model, otherwise a
Laplace-smoothed fitted naive Bayesian network. Missing sensor variables are marginalized.
`ds_inference(scene, optimized=True)` exposes `details.conflict`, `ignorance`,
`mass`, `combination`, `source_reliabilities`. Baseline uses Dempster normalization;
optimized discounts sources and transfers high conflict to ignorance (Yager).

## Training and experiments
`generate_dataset(n, seed, noise=0.0, missing=0.0, conflict=0.0)` returns a list of
`(observed_scene, clean_label)` pairs. All rates are floats [0,1]. The label is
computed before observation perturbation using `oracle(latent_scene)`. Perturbations
never use the label. Camera/radar values are synthetic measurements of explicit
continuous physical risk cues, not a label lookup. These data demonstrate a teaching
policy; they do not establish road-driving performance.
`train_model(samples)` returns a JSON-serializable dict with `priors`, `cpt`,
`feature_states`, `sample_count`, `version`. Use separate training/test seeds.
`oracle(scene)` returns a label string under the declared stopping-distance/TTC policy.

## Declared policy and grounding

Each input is a single time snapshot, with a finite vehicle domain `V={ego}`.
The knowledge base is the grounding of these universally quantified first-order
definite Horn templates. Quantifiers apply to the entire row:

| ID | Template (∀v∈V) |
|---|---|
| R01 | Vehicle(v) ∧ Observed(v) → Assessed(v) |
| R02 | Assessed(v) ∧ PedestrianCritical(v) → HardStop(v) |
| R03 | Assessed(v) ∧ RedCritical(v) → HardStop(v) |
| R04 | CollisionImminent(v) → CollisionRisk(v) |
| R05 | GapUnsafe(v) → CollisionRisk(v) |
| R06 | HardStop(v) → Danger(v) |
| R07 | Assessed(v) ∧ CollisionRisk(v) → Danger(v) |
| R08 | TTCShort(v) → Caution(v) |
| R09 | HeadwayShort(v) → Caution(v) |
| R10 | SignalRestricted(v) → Caution(v) |
| R11 | PedestrianPresent(v) → Caution(v) |
| R12 | RoadSlippery(v) → LowGrip(v) |
| R13 | LowGrip(v) → Caution(v) |
| R14 | VisibilityPoor(v) → Caution(v) |
| R15 | Assessed(v) ∧ ConditionsClear(v) → Safe(v) |

The numeric observation adapter emits ground facts, e.g. `Vehicle(ego)`.
The engine does not implement arbitrary first-order unification, existential
quantification, unrestricted resolution, or temporal planning. All conclusions
are forward chaining on the finite grounded positive Horn subset. Starting with
F₀, repeatedly apply T(F)=F∪{h | (b₁∧…∧bₖ→h)∈KB, {b₁,…,bₖ}⊆F} until F*=T(F*).
Monotonicity and finitely many ground atoms ensure termination; soundness and
least-model completeness are relative to this KB and correct input facts.
Danger and Caution may both be derived; the action selector uses danger > caution
> safe. This priority is a decision policy, not an additional logical theorem.

For speed v in m/s, d_stop=1.2v+v²/(2μg), where g=9.81 and μ=.75/.45/.18 for
dry/wet/ice. These are declared teaching constants. TTC=d/max(v−v_lead,0),
represented as null when not approaching. Dangerous conditions are a pedestrian
within max(d_stop+5,15), a red light within d_stop+5, TTC<2, or an approaching
speed >2 km/h with d≤max(4,d_stop). Caution conditions are TTC<4, headway<2s,
red/yellow signal, a pedestrian, wet/ice, or rain/fog. `ConditionsClear` is an
explicit preprocessed assertion that none of these observed conditions holds;
it is not inferred from missing facts. Ground-fact preprocessing assumes the
non-sensor scene inputs are available. The simplified single `distance` field
represents the relevant object or stop boundary in a scene, not a complete map.

## Probability and evidence semantics

Bayes posterior is a normalized P(Y)∏P(Eᵢ|Y); expert CPTs are assumptions and fitted
CPTs use (count+alpha)/(observed_count+alpha×states). Missing camera/radar values
are marginalized. Correlated features can overstate certainty: no calibration or
real-world probability guarantee is claimed. With k classes, n samples and p
features, fitting is O(np), inference O(kp), memory O(kΣstates).

For a source score x∈[0,1], singleton support is
q_safe=max(0,1−2x), q_caution=1−|2x−1|, q_danger=max(0,2x−1).
With source reliability r, m(k)=.85r q_k, m(Θ)=1−.85r. A missing source has
m(Θ)=1. Dempster conflict K=Σ_{i≠j}m₁(i)m₂(j). Nonempty unnormalized singleton
mass is m₁(k)m₂(k)+m₁(k)m₂(Θ)+m₁(Θ)m₂(k). Dempster divides all nonempty masses
by 1−K. The optimized version applies reliability/visibility discounts and, when
discounted K>.6, uses Yager's transfer of K to Θ instead. Output probabilities
are the pignistic transform BetP(k)=m(k)+m(Θ)/3, not empirical accident risk.
For this singleton-plus-Θ model, combination costs O(k²); general 2^k focal sets
would be more expensive. Reliability discounts are heuristics, not learned sensor
calibration; improved safety or accuracy must be assessed from experiment data.

The hybrid is a declared opinion pool with rule weight .2, D-S weight
.35(1−m(Θ)), and Bayes carrying the remainder. Shared evidence is not multiplied
again. Near pedestrian and red-light constraints alone impose a brake; ordinary
rules do not universally override uncertainty. Parameters are fixed teaching
choices, and the hybrid is not guaranteed to outperform its components.
