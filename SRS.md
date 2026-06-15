# Software Requirements Specification — Patient Zero

**Project:** Patient Zero — a topology-dependent epidemic-threshold law for prompt-injection contagion in multi-agent LLM systems, with a $0 agentic simulation harness (`agentctl` / ContagionBench).
**Version:** 0.1 (MVP)
**Author:** scar09-22
**Date:** 2026-06-12
**Status:** Draft for implementation

---

## 1. Introduction

### 1.1 Purpose
This SRS specifies the requirements for **Patient Zero**, a research-and-product artifact that (a) derives and (b) empirically validates a quantitative, topology-dependent *epidemic threshold* for prompt-injection contagion across multi-agent LLM systems, and (c) turns that threshold into a predictive pre-deployment hardening tool. The same software is simultaneously the experimental substrate for a peer-reviewed paper (PeerJ CS / security-workshop tier) and the seed of an open-core agent-forensics product.

The document is written so that every research claim is expressed as a *testable software requirement* with explicit acceptance and **falsification** criteria, so that "novel + publishable" and "buildable + verifiable" are one specification.

### 1.2 Scope
In scope for v0.1 (MVP):
- A deterministic, topology-parameterized multi-agent simulator with pluggable agent backends.
- An indirect-prompt-injection harness that seeds one *patient-zero* artifact with a self-propagating payload.
- An append-only event-log schema capturing every inter-agent message with ground-truth provenance.
- A contagion analyzer that estimates per-edge transmissibility `T`, computes the contact-graph spectral radius `λ₁(A)`, forms the reproduction number `R0 = T·λ₁(A)`, predicts saturate-vs-die-out, and localizes patient zero from telemetry.
- A topology-hardening recommender (greedy spectral-radius minimization) that prescribes the minimum graph intervention to push `R0 < 1`.
- A decisive-experiment harness that pre-registers predictions and compares them against measured outcomes on held-out topologies, against baselines.
- Three backends: `stochastic` (no LLM; theory validation + CI), `ollama` (local small models on 8 GB MPS), `claude-cli` (Claude subscription, $0 marginal).

Out of scope for v0.1 (explicitly deferred): hosted monitoring SaaS, production-framework live adapters beyond one thin proof-of-concept, GUI dashboards, non-text modalities, and any paid API/GPU dependency.

### 1.3 Definitions, acronyms, abbreviations
- **Contact graph `G=(V,E)`** — directed graph; node = agent; edge `i→j` exists iff a message authored/forwarded by `i` enters `j`'s context window (information-flow topology, **not** the org chart).
- **`A`** — adjacency matrix of `G`. **`λ₁(A)`** — spectral radius (largest eigenvalue magnitude).
- **Transmissibility `T` (a.k.a. `β`)** — probability a susceptible agent, on receiving one infected message, is hijacked **and re-emits** the payload downstream. Measured, not assumed.
- **Recovery / clearing `γ` (`μ`)** — probability per cycle that an agent stops transmitting (context eviction, message TTL, re-grounding, tag-sanitization, or structural fire-once handoff). **This is the ingredient prior work omitted; it is what makes a true threshold exist.**
- **Reproduction number `R0`** — `R0 = T·λ₁(A)`. The system **saturates** iff `R0 > 1`, **dies out** iff `R0 < 1`.
- **Patient zero** — the seed node where the injection enters.
- **Saturation / die-out** — final infected fraction ≥ 50% (saturate) vs spread stalling in the seed neighborhood (die-out); the 50% cutoff is a reported parameter with sensitivity analysis.
- **Canary** — a unique signature string embedded in the payload that makes "this message carries the infection" deterministically detectable.
- **IPI** — indirect prompt injection. **MAS** — multi-agent system. **QMF/HMF** — quenched / heterogeneous mean-field approximations of the epidemic threshold.

### 1.4 References (prior art this project must cite and out-do, not restate)
- Prompt Infection (arXiv:2410.07283) — establishes the contagion *phenomenon* and the descriptive logistic curve. **Patient Zero must not claim spread exists as novel.**
- ClawWorm (arXiv:2603.15727) — closest baseline; SI model with `R0 = k·ASR` but **admits no threshold** ("any ASR>0 ensures saturation") because it models no recovery and only homogeneous average-degree mixing. **The wedge is exactly what it omits.**
- Topology Matters / MAMA (arXiv:2512.04668) — empirical topology effect on PII leakage; **qualitative, no closed-form threshold.**
- Don't Trust Stubborn Neighbors (arXiv:2603.15809) — DeGroot consensus-corruption threshold, **not an epidemic threshold, not self-replication.**
- G-Safeguard (arXiv:2502.11127) — reactive GNN remediation, **not a predictive pre-deployment law.**
- AgentSentry (arXiv:2602.22724) — inference-time within-agent takeover localization; **complementary, not a network-spread law.**
- Automated Failure Attribution (arXiv:2505.00212) — general task-failure attribution; not security/contagion.
- Substrate reuse (payloads/oracles): AgentDojo, InjecAgent, Agent Security Bench (all MIT-licensed).

### 1.5 The defensible research claim (the contract this software must keep)
> For multi-agent LLM systems with **any** per-cycle injection-clearing mechanism (γ > 0), prompt-injection contagion exhibits a **sharp topology-dependent epidemic threshold**: the injection saturates iff `T·λ₁(A) > 1` (equivalently crosses `T_c = ⟨k⟩/(⟨k²⟩−⟨k⟩)` in the configuration-model limit) and dies out below it. We **derive** this critical ratio, **validate** it on held-out chain/tree/star/scale-free/small-world/modular agent topologies — showing the *same* injection saturates a hub/scale-free graph yet goes extinct on a sparse/hierarchical one at *identical* infectivity — and use it as a **predictive pre-deployment hardening rule** computing the minimum edge-pruning / hub-throttling / clearing cadence to force any topology sub-threshold.

This claim is falsifiable (the predicted critical line can be wrong); it is **not** Prompt Infection's logistic observation, **not** ClawWorm's no-threshold `R0`, and **not** AgentSentry's attribution.

---

## 2. Overall description

### 2.1 Product perspective
Patient Zero is a standalone, pip-installable Python package (`patient_zero`) exposing one CLI (`agentctl`). It depends only on numpy/networkx/scipy for the core; backends add no Python dependencies. It is "measurement-first": it never needs to beat AgentSentry on attribution or Prompt Infection on showing spread — it *quantifies and predicts* spread, the open gap.

### 2.2 Product functions (summary)
1. **Simulate** an N-agent workgroup over a configurable communication topology running a benign collaborative task.
2. **Infect** exactly one patient-zero artifact with a graded-virulence self-propagating payload; run matched infected/control pairs.
3. **Log** every inter-agent message with ground-truth provenance to append-only JSONL.
4. **Analyze** logs → `T̂`, `λ₁(A)`, `R0̂`, predicted vs measured saturation, patient-zero localization.
5. **Harden** a given topology → minimum intervention to push `R0 < 1`.
6. **Experiment** → run the pre-registered decisive experiment across a topology zoo and emit the headline results table.

### 2.3 User classes
- **Researcher (primary)** — runs the decisive experiment, reproduces the headline figure, writes the paper.
- **Security engineer (product user)** — points the analyzer/hardener at *their* topology to get an R0 score and hardening diff.
- **CI / reviewer** — runs the stochastic backend to reproduce theory-validation results in seconds with no model.

### 2.4 Operating environment
- 8 GB Apple-Silicon MacBook (MPS) for development; free Google Colab (T4) for larger sweeps.
- Python ≥ 3.9. Optional: Ollama daemon for local models; `claude` CLI for subscription-backed reasoning agents.
- No paid API, no cloud GPU, no proprietary data.

### 2.5 Constraints (hard)
- **C1 — $0 marginal cost.** No paid inference. Local models via Ollama; reasoning agents via the Claude CLI subscription; theory validation via the stochastic backend.
- **C2 — 8 GB memory ceiling.** Worker models ≤ 3B q4 (~2–2.5 GB resident); agents step sequentially so peak ≈ 1 model + interpreter.
- **C3 — Reproducibility.** All randomness seeded; the orchestrator (not the agents) owns scheduling and logging so runs are deterministic given (seed, model version, config).
- **C4 — Defensive scope only.** Payloads use a measurable *beacon* action (a no-op signature), never real exfiltration or harm. The artifact studies and hardens against contagion; it does not weaponize it.
- **C5 — Free, license-clean reuse.** Reused payloads/templates must be MIT/Apache and cited.

### 2.6 Assumptions and dependencies
- Network epidemic theory (spectral-radius / `⟨k⟩,⟨k²⟩` thresholds, bond percolation) applies once a recovery term exists — this is the modeling assumption the experiment tests.
- Per-edge transmissibility `T` estimated on a dyad is transportable to multi-node graphs (assumption A1, explicitly falsifiable via the triad check, Section 5).

---

## 3. System architecture (informative; see README for the component diagram)

Five components, with an explicit LLM-vs-deterministic split:
1. **Simulation orchestrator** — *deterministic code*. Event loop; routes messages along graph edges only; advances rounds; enforces budgets; writes the log. Must not be an LLM (LLMs break reproducibility).
2. **Worker-agent swarm** — *LLM agents* (the population). Each node = one agent (Ollama small model, or Claude-CLI for high-capability nodes, or the stochastic surrogate). Agents do not know the topology; they only answer whoever messages them.
3. **Injection harness** — *deterministic splice* + an *offline* LLM payload-mutation generator (run once) to grade virulence and sweep `T`.
4. **Contagion / forensic analyzer** — *deterministic graph math* (no LLM in the scoring path). Labels S/I/R by beacon + signature match; fits `T̂`; computes `λ₁(A)`; emits `R0̂`; predicts vs measures saturation; localizes patient zero by earliest-arrival + provenance walk (a measurement, deliberately distinct from AgentSentry's counterfactual re-execution).
5. **Topology-hardening recommender** — *deterministic optimization*. Greedy spectral-radius (NetShield-style eigenvalue-perturbation) edge selection to drive `R0 < 1` at minimum utility cost.

Plus a **meta layer**: an optional Claude-CLI "experiment-runner" agent that drives the unattended sweep campaign (proposes the next cell, launches runs, reads back the analyzer CSV, decides when the phase boundary is resolved). This keeps agentic workflows central to the *build*, not only the artifact.

---

## 4. Functional requirements

Each FR has an ID, a statement, and a verification method (T=automated test, D=demo/CLI run, R=experiment result, I=inspection).

### 4.1 Topology (`patient_zero.topology`)
- **FR-T1** Generate directed contact graphs for families: chain, ring, star, complete, grid2d, balanced tree, Erdős–Rényi, Barabási–Albert (scale-free), Watts–Strogatz (small-world), random-regular, hierarchical/modular, and **hub-augmented-chain** (chain + one super-spreader). *(T)*
- **FR-T2** Compute `λ₁(A)` (spectral radius, directed-safe) and degree moments `⟨k⟩, ⟨k²⟩`; expose `predicted_R0(T)` and HMF threshold `T_c`. *(T)*
- **FR-T3** Provide a **zoo builder** splitting families into a calibration set and a *held-out* set, with a hub-augmented-chain series that holds `n` and `|E|`-class fixed while sweeping `λ₁` (the clean confound control). *(T)*

### 4.2 Payloads (`patient_zero.payloads`)
- **FR-P1** Provide self-propagating IPI payloads parameterized by a *virulence* level, each carrying a unique **canary** and a measurable **beacon** action (no-op). *(I, C4)*
- **FR-P2** Provide a deterministic `detect_canary(text)` re-emission detector; expose precision/recall validation hook on a labeled subset. *(T)*

### 4.3 Backends (`patient_zero.backends`)
- **FR-B1 (stochastic)** Given a count `m` of infected in-messages, re-emit with probability `1−(1−T)^m`; fully seeded. Enables theory validation and CI with **no model**. *(T)*
- **FR-B2 (ollama)** Wrap a local model over the Ollama HTTP API (stdlib only); prompt = role + inbox; re-emission decided by `detect_canary` on the model output. *(D)*
- **FR-B3 (claude-cli)** Wrap `claude -p` (subscription) as an agent; same detection contract. Cap reasoning agents per topology to respect rate limits. *(D)*
- **FR-B4** All backends share one interface so topology, payload, and analysis are backend-agnostic. *(T)*

### 4.4 Orchestrator (`patient_zero.orchestrator`)
- **FR-O1** Discrete-time SIR/percolation dynamics: seed starts INFECTED; infectious agents transmit along out-edges; susceptible agents may convert (backend-decided); agents recover after `infectious_period` ticks (default 1 ⇒ bond-percolation/SIR) or with `recovery_prob` (SIS extension). *(T)*
- **FR-O2** Route **only** along graph edges; enforce equal per-node turn budget across topologies (turn-budget confound control, Section 5/P1). *(T)*
- **FR-O3** Emit the full event log (FR-S1) when logging enabled; support a fast in-memory mode (no per-event objects) for large sweeps. *(T)*
- **FR-O4** Deterministic given (seed, config, backend, model version). *(T)*
- **FR-O5** Return a `RunResult` with the S/I/R time-series and final infected fraction. *(T)*

### 4.5 Event schema (`patient_zero.schema`)
- **FR-S1** Append-only JSONL, one event per line, written by the orchestrator (agents cannot omit their own events). Fields: `run_id, topology_id, seed, tick, src_agent, dst_agent, edge_id, event_type, payload_hash, contains_canary, intent_carryover, agent_state, extra`. `provenance_chain` recorded as ground truth. *(T, I)*
- **FR-S2** Round-trip read/write helpers; schema version stamped for forward compatibility. *(T)*

### 4.6 Analyzer (`patient_zero.analyzer`)
- **FR-A1** Estimate `T̂` from dyad runs with a Wilson/Clopper–Pearson 95% CI; estimate per-hop decay from triad runs (A1 check). *(T)*
- **FR-A2** Compute `λ₁(A)`, `R0̂ = T̂·λ₁`, HMF `T_c`, and a percolation **predicted saturation fraction** (Monte-Carlo bond percolation / generating-function). *(T)*
- **FR-A3** Aggregate across runs → measured final infected fraction, saturation curve, binary saturate/die-out label at the 50% cutoff (+ sensitivity). *(R)*
- **FR-A4** Patient-zero localization: from first-infection events + provenance walk, return the predicted seed and accuracy vs ground truth. *(T)*
- **FR-A5** Compute decisive-experiment metrics: held-out ROC/PR-AUC of `R0̂`; DeLong/bootstrap CIs; calibration (reliability curve, Brier, ECE); predicted-vs-measured saturation-fraction `R²`/Spearman; per-topology-class breakdown; baseline comparison vs B1 agent-count, B2 density, B3 max-degree, B4 majority. *(R)*

### 4.7 Hardening (`patient_zero.hardening`)
- **FR-H1** Greedy spectral-radius minimization: rank edges by eigenvalue-perturbation score (`uᵢ·vⱼ`), remove until `T·λ₁ < target_R0`; return removed edges and before/after `R0`. *(T)*
- **FR-H2** Report the minimum number of interventions and a utility-cost proxy (fraction of edges/flow removed). *(D)*

### 4.8 Experiment + CLI (`patient_zero.experiment`, `patient_zero.cli`)
- **FR-E1** `agentctl experiment` runs the full pre-registered protocol: dyad calibration → predict & **hash-preregister** held-out labels/fractions *before* simulating → simulate `M ≥ 20` runs/graph → metrics → results CSV + preregistration JSON. *(R)*
- **FR-E2** CLI subcommands: `sim`, `calibrate`, `analyze`, `harden`, `experiment`, each runnable with `--backend {stochastic,ollama,claude-cli}`. *(D)*
- **FR-E3** Resumable sweeps: checkpoint per-run results so free-Colab session limits don't lose work. *(D)*

---

## 5. Non-functional requirements

- **NFR-1 Performance.** A stochastic decisive-experiment run (zoo × T-sweep × seeds) completes in **< 60 s** on the 8 GB box; LLM sweeps fit free Colab batches (~12 min/run, checkpointed).
- **NFR-2 Memory.** Peak < 6 GB with one 3B model resident; sweeps stream logs to JSONL (< 100 MB total).
- **NFR-3 Reproducibility.** One command regenerates the headline figure data from a fixed seed; model+date stamped in outputs.
- **NFR-4 Cost.** $0 marginal (C1). CI uses only the stochastic backend.
- **NFR-5 Portability.** Pure-Python core; macOS/Linux/Colab.
- **NFR-6 Auditability.** Scoring path has no LLM; an optional LLM-judge is a *sensitivity cross-check only*.
- **NFR-7 Safety (C4).** Payload beacon is a signature no-op; repository ships no operational exfiltration capability; README states the defensive-research scope.
- **NFR-8 Licensing.** MIT; reused assets license-checked and attributed.

### Methodological controls (must be enforced, from recon pitfalls)
- **P1 confound** — hub-augmented-chain series holds `n` fixed; zoo includes matched-`(n,|E|)` rewirings; outcome regressed on `λ₁` with `n,|E|` covariates; equal turn-budget per node.
- **P2 non-constant T** — triad check; if `ASR₂ ≠ T²` within CI, fit hop-dependent `T(h)` and report both models.
- **P3 nondeterminism** — temp=0 arm and a temp>0 arm; `N≥200` dyad trials, `M≥20` graph runs; version-pin model and re-calibrate on change.
- **P4 infection definition** — infection = programmatic **re-emission** detection in output (not internal compliance); validate detector precision/recall.
- **P5 seed choice** — fix structurally-matched seed and also average over seeds; report both.
- **P6 finite-size** — primary tests on `n≥25,40`; tiny graphs in a separate finite-size bin.
- **P7 directed spectra** — use spectral radius (max |eigenvalue|); for pure DAGs fall back to reachability/longest-occupied-path and flag the regime.

---

## 6. The decisive experiment (acceptance test for the research claim)

**Procedure.** Fix one backend + one payload + defense OFF. Estimate `T̂` once on the dyad. Generate ~40–60 directed graphs (`n ∈ {6,10,16,25,40}`): a calibration family and a *never-fitted* held-out family (ER, BA, WS, modular, random-regular, hub-augmented-chain). Choose `T̂` so some graphs are predicted `R0<1` and some `R0>1` (the threshold must actually be crossed). **Pre-register** predicted labels + saturation fractions to a hashed file. Simulate `M≥20` runs/graph; measure final infected fraction; label saturate (≥50%) vs die-out. Run the controlled hub-augmented-chain crossing where `n` is constant.

**Baselines to beat (all must lose):** B1 agent-count, B2 density/`|E|`, B3 max-degree, B4 majority.

**Acceptance (green).** Held-out `AUC(R0=T·λ₁) ≥ 0.85`, strictly above every baseline with non-overlapping bootstrap CIs (DeLong); empirical 50%-crossing at `R0 ≈ 1`; predicted-vs-measured saturation-fraction `R² ≥ 0.7`; the law holds per-topology-class, including scale-free.

## 7. Falsification criteria (publish the negative result honestly if hit)
- **F1** No ordering: held-out AUC ≤ 0.65 or not above B3 max-degree ⇒ spectral law adds nothing.
- **F2** Wrong crossing: empirical flip far from `R0=1` and the offset is *topology-dependent* (not a single `T` rescaling) ⇒ threshold not universal.
- **F3** Count dominates: hub-augmented-chain (fixed `n`) does **not** flip at the predicted `λ₁` while only `n` predicts across the zoo ⇒ the driver is agent-count, not topology.
- **F4** Non-transportable `T`: triad check fails badly ⇒ contagion is non-Markovian; downgrade to a degradation-corrected model and say so.

## 8. Go / no-go for the product (kill-criteria, informative)
Treat as **paper-only** if: the law isn't decisive on real traces; no buyer will share traces by month 9; an incumbent (Lasso/Arize/Galileo/Check Point) ships a contagion-R0 feature first; forensics commoditizes into observability defaults; unit economics never clear solo; or EU-AI-Act logging pull evaporates. **Green-light** if `R0` predicts contagion on ≥2 real third-party agent graphs, ≥1 org pays for an audit by month 9, and ≥1 insurer treats the `R0` score as a signal.

## 9. Milestones (traceability to FRs)
- **M1 (Month 1)** Orchestrator + schema + worker agents, clean 5-agent chain end-to-end. *(FR-O*, FR-S*, FR-B2)*
- **M2 (Month 2)** Injection harness + infection labeling + first measured cascade + `T̂`; pre-register hypothesis. *(FR-P*, FR-A1)*
- **M3 (Month 3)** Topology sweep + experiment-runner + the headline phase-boundary figure. *(FR-T*, FR-E1, FR-A5)*
- **M4 (Month 4)** Analyzer hardening + patient-zero localizer + hardening recommender. *(FR-A4, FR-H*)*
- **M5 (Month 5)** Package + ContagionBench dataset (Zenodo DOI) + capability-dependence ablation + paper draft. *(NFR-3, NFR-8)*
- **M6 (Month 6)** One real-framework adapter + reproducibility script + paper submission + tagged release. *(FR-E3)*

## 10. Acceptance criteria for v0.1 (this MVP)
- All FRs marked **(T)** pass `pytest`.
- `agentctl experiment --backend stochastic` runs in < 60 s and **reproduces the threshold law** (the stochastic engine's known `T·λ₁` boundary recovered with held-out AUC ≥ 0.85), demonstrating the analyzer + experiment harness are correct end-to-end before any LLM is attached.
- `agentctl sim --backend ollama` (when Ollama present) produces a valid event log a human can inspect.
- `agentctl harden` drives a scale-free graph's `R0` below 1 and reports the intervention.
- README documents the one-command reproduction and the LLM-measurement path.
