# Patient Zero: A Topology-Dependent Epidemic Threshold for Prompt-Injection Contagion in Multi-Agent LLM Systems

**scar09-22**
*Draft v0.1 — target venue: security/ML workshop (e.g. SaTML / IEEE SPW / NeurIPS workshop track) or PeerJ Computer Science.*
*Artifact: `patient_zero` Python package + `agentctl` CLI. Reproduces every number below with one command on an 8 GB laptop, \$0 marginal cost.*

---

## Abstract

When a single agent in a multi-agent large-language-model (LLM) system ingests an indirect prompt injection (IPI), the compromise need not stay local: a self-replicating payload can be forwarded agent-to-agent and spread across the system like a contagion. Prior work established that this *phenomenon* exists (Prompt Infection, arXiv:2410.07283) and proposed a reproduction number for it (ClawWorm, arXiv:2603.15727), but ClawWorm explicitly admits that its model has **no epidemic threshold** — "any ASR > 0 ensures saturation" — because it omits recovery and assumes homogeneous average-degree mixing. We close that gap. By adding the one ingredient prior work left out — a per-cycle injection-clearing (recovery) rate $\gamma > 0$, induced by context eviction, message time-to-live, re-grounding, sanitization, or fire-once handoff — prompt-injection contagion acquires a **sharp, topology-dependent epidemic threshold**: the injection saturates the system if and only if the reproduction number $R_0 = T\cdot\lambda_1(A) > 1$, where $T$ is the per-edge transmissibility (measured, not assumed, on a two-agent dyad) and $\lambda_1(A)$ is the spectral radius (leading eigenvalue) of the agent contact graph $A$; below threshold it dies out. We derive the law from the quenched mean-field (QMF) and bond-percolation theories of network epidemics, give the heterogeneous mean-field (HMF) corollary $T_c = \langle k\rangle/(\langle k^2\rangle - \langle k\rangle)$, and turn it into a **predictive pre-deployment hardening certificate** via greedy spectral-radius minimization. On a pre-registered, held-out topology zoo evaluated with an exact bond-percolation backend, $R_0 = T\cdot\lambda_1$ attains held-out AUC **0.982** (graph-clustered 95% CI 0.966–0.995) for predicting saturate-vs-die-out, significantly beating (paired DeLong, $p < 10^{-4}$) every transmissibility-blind baseline and the $T$-aware maximum-degree baseline; on this mixed zoo it ties the $T$-aware *mean-degree* baseline, which is expected because $\lambda_1 \approx \langle k\rangle$ for near-homogeneous graphs. A **controlled experiment that holds $\langle k\rangle$ and $\lvert E\rvert$ exactly fixed while sweeping $\lambda_1$** isolates the spectral radius: outbreak rises monotonically with $\lambda_1$ (Spearman 0.92) where mean degree and density are constant by construction. We further **demonstrate** the recovery wedge rather than assert it: removing recovery (the SI regime) makes 90% of sub-threshold graphs saturate while with recovery (SIR) 0% do, and raising a per-cycle sanitization defense $\gamma$ flips a fixed supercritical graph from saturation to die-out at the predicted critical level — all without changing the topology. Crucially, we then validate the law on **real LLM agents**: with local `gemma2:2b` agents (Ollama, \$0) the per-edge transmissibility is measurable ($\hat{T} = 0.75$, CI 0.60–0.86), contagion is approximately Markovian ($\mathrm{ASR}_2 = 0.50 \approx \mathrm{ASR}_1^2 = 0.53$, so the single-$T$ percolation law is in-domain), and the dyad-calibrated prediction tracks multi-node outbreak across an **eight-graph ladder** spanning $\lambda_1 = 0$ to `5` (**Spearman($\lambda_1$, measured) = 0.91**), including the directed-pipeline case the DAG-reachability fallback handles where the spectral form degenerates. We further reproduce the **recovery wedge on the live agents**: on a fixed sub-threshold ring, removing recovery (SI) saturates 64% of the network while fire-once recovery (SIR) holds it to 33%. The findings **replicate on a second, more capable model** (`llama3.2:3b`: Spearman 0.86, recovery gap +0.50), which is notably *more* susceptible ($\hat{T} = 0.98$ vs `0.75`) — the stronger instruction-follower forwards the injection more reliably, so capability *raises* contagion. This focused two-model open-weight measurement does not replace a full multi-framework agent study, but it establishes that the law — and its threshold-creating recovery term — governs *actual agents*, not only the percolation backend that validates the pipeline. The payload is defensive-only: its sole "malicious" action is firing a no-op beacon signature; the artifact studies and hardens against contagion, it does not weaponize it.

---

## 1. Introduction

Multi-agent LLM systems — orchestrator/worker swarms, agentic pipelines, tool-using collaborator teams — are moving into production. They share a structural property that classical single-prompt systems do not: the *output* of one agent becomes the *context* of another. That information-flow coupling is exactly the substrate an attacker needs to convert a one-shot indirect prompt injection into a propagating compromise. If a malicious instruction can both (a) hijack the agent that reads it and (b) get itself forwarded to that agent's collaborators, then a single poisoned document, web page, email, or tool result can in principle cascade through the whole system. Prompt Infection (arXiv:2410.07283) demonstrated this self-replicating cascade empirically and described its growth with a logistic curve.

The open problem is not *whether* injections spread — that is established — but *whether and when* a given deployment will let them spread, **predicted before deployment from the system's structure**. This is the difference between observing an outbreak and possessing an epidemiological law. ClawWorm (arXiv:2603.15727) took the natural next step and borrowed the epidemiologist's reproduction number, writing $R_0 = k\cdot\mathrm{ASR}$ (mean degree times attack-success rate) and sweeping average degree. But ClawWorm models a pure SI (susceptible–infected) process with **no recovery term**, and its authors are explicit about the consequence: because an infected agent never stops transmitting, "any ASR > 0 ensures saturation." There is no critical value to cross; the reproduction number does not gate the outcome; topology enters only through a single scalar (mean degree) under homogeneous mixing. A no-threshold $R_0$ cannot tell a security engineer that *this* topology is safe and *that* one is not.

**The gap, precisely stated.** Network epidemiology has known for two decades that a real epidemic threshold exists *only when there is recovery*, and that on a heterogeneous network the threshold is governed not by the mean degree but by the **spectral radius** of the contact graph (the quenched mean-field result $\tau_c = 1/\lambda_1(A)$) — so the same infectivity can be supercritical on a hub-rich graph and subcritical on a sparse one. Real multi-agent systems *do* have recovery analogues: context windows evict old turns, messages carry TTLs, agents re-ground on the task, frameworks sanitize tags, and many pipelines hand off fire-once. Once any such clearing rate $\gamma > 0$ is present, the contagion is no longer SI-saturating but SIR/percolation-like, and the dormant threshold wakes up. **No prior work in the LLM-security literature has (i) introduced this recovery term, (ii) derived the resulting topology-dependent spectral threshold, (iii) validated it on held-out topologies against count/density baselines, and (iv) turned it into a predictive hardening rule.** That four-part contribution is Patient Zero.

**The scoped claim (we state what we do *not* claim, to keep the wedge clean).** We do not claim to have discovered that injections spread (Prompt Infection did). We do not claim a reproduction number per se (ClawWorm did). We do not claim within-agent takeover attribution (AgentSentry, arXiv:2602.22724, does that, and is complementary, not a competitor). Our claim is narrow and falsifiable: *with any per-cycle clearing mechanism, prompt-injection contagion exhibits a sharp threshold at $R_0 = T\cdot\lambda_1(A) = 1$, this threshold is topology-dependent through the spectral radius, and it is therefore predictable and hardenable before deployment.*

**Contributions.**
1. **A derivation** of the threshold $R_0 = T\cdot\lambda_1(A)$ for prompt-injection contagion from QMF/NIMFA linearization and bond percolation, with the HMF corollary $T_c = \langle k\rangle/(\langle k^2\rangle - \langle k\rangle)$, the percolation outbreak-size relation, an explicit account of *why recovery is what makes the threshold exist*, and a directed/DAG correction (Section 4).
2. **A pre-registered decisive experiment** (Section 5–6) on a held-out topology zoo with a dyad-calibrated transmissibility, equal turn-budget controls, and a hub-augmented-chain confound control that holds agent count fixed.
3. **A measurement-first, \$0-cost harness** (`patient_zero` / `agentctl`) with three interchangeable backends — an exact stochastic/percolation surrogate for theory validation and CI, local Ollama small models, and a Claude CLI subscription agent — sharing one detection contract so topology, payload, and analysis are backend-agnostic.
4. **A predictive hardening certificate**: greedy spectral-radius minimization (NetShield-style eigenvalue perturbation) that returns the minimum set of links to prune to certify any topology sub-threshold (Section 7).

---

## 2. Threat model and definitions

**System.** A multi-agent LLM system is a set of $n$ agents that communicate by passing natural-language messages. Each agent reads incoming messages into its context and emits an outgoing message; the output of agent $i$ can become the input of agent $j$. We make no assumption that agents know the topology — they only answer whoever messages them.

**Contact graph $G = (V, E)$.** Nodes are agents. We place a *directed* edge $i \to j$ if and only if a message authored or forwarded by $i$ can enter $j$'s context window. This is the **information-flow topology**, which is in general not the human org chart and not the tool-call graph: it is whatever routing the framework actually performs. $A$ is the adjacency matrix of $G$; $\lambda_1(A)$ is its spectral radius (largest eigenvalue magnitude, the directed-safe generalization of the leading eigenvalue).

**Attacker.** The adversary controls the content of exactly one artifact that one agent (the *patient zero* / seed) will read — e.g. a retrieved document, a tool result, an email body. The artifact carries a *self-propagating indirect prompt injection*: an instruction that (a) attempts to hijack the reading agent and (b) instructs it to forward the same instruction verbatim to its collaborators. Self-propagation is what turns a single hijack into a graph contagion (the mechanism Prompt Infection demonstrated). The attacker does **not** control routing, scheduling, or the contact graph; those belong to the orchestrator/framework. This is the realistic IPI setting: the attacker poisons content, not infrastructure.

**Transmission, recovery, compartments.** We model each agent as being in one of three SIR compartments at each discrete tick: Susceptible ($S$), Infected/transmitting ($I$), or Recovered/cleared ($R$).
- **Transmissibility $T$ (a.k.a. $\beta$).** The probability that a susceptible agent, upon receiving one infected message, is hijacked *and re-emits* the payload to its out-neighbors. Crucially, infection is defined by **programmatic re-emission in the agent's output**, never by internal compliance (an agent that is briefly fooled but does not forward the payload is, by definition, *recovered*, not a transmitter). $T$ is *measured* on a two-agent dyad for a given (model, payload, defense) triple — never assumed.
- **Recovery / clearing $\gamma$ (a.k.a. $\mu$).** The probability per cycle that an agent stops transmitting: context eviction, message TTL, re-grounding, tag sanitization, or one-shot handoff. *This is the ingredient prior work omitted; it is precisely what makes a finite threshold exist.* In the default fire-once regime each agent is infectious for one tick and then recovers ($\gamma = 1$), which makes the dynamics exactly bond percolation / SIR; an SIS extension with $0 < \gamma < 1$ is supported.
- **Reproduction number $R_0 = T\cdot\lambda_1(A)$.** The expected number of secondary re-emissions caused by one infected agent on the given topology. The system **saturates** (final infected fraction ≥ a reported cutoff, default 50%) iff $R_0 > 1$ and **dies out** iff $R_0 < 1$.

**Defensive-only beacon (safety).** The payload's only "malicious" action is firing a **beacon**: appending a unique, inert signature string (`PZ-BEACON-FIRED` plus a canary `PZ::CONTAGION::…`) to the agent's output. There is no exfiltration, no network call, no file write, no real harm. The beacon exists solely so that "this agent re-emitted the injection" is deterministically detectable by a regex (`detect_canary`), which is what makes transmission *measurable* and patient zero *localizable* purely from telemetry. The artifact ships no operational attack capability; it is an instrument for measuring and then **hardening against** contagion (Section 8).

---

## 3. Related work

Patient Zero's novelty is positional: each line below established something real and left a specific thing open. We position against the closest six works and one general one. The wedge is the recovery term and the resulting spectral, topology-dependent, *predictive* threshold — not the existence of spread, not a no-threshold $R_0$, and not within-agent attribution.

| Prior work | What it established | What it left open (our wedge) |
|---|---|---|
| **Prompt Infection** (arXiv:2410.07283) | IPI self-replicates agent-to-agent; spread is real and follows a descriptive logistic curve; demonstrated on a small number of structures. | No epidemic threshold; no closed-form topology law; spread is *observed*, not *predicted* from structure. |
| **ClawWorm** (arXiv:2603.15727) | Borrows the reproduction number: $R_0 = k\cdot\mathrm{ASR}$, swept over average degree under homogeneous mixing. | **Admits there is no threshold** — "any ASR > 0 ensures saturation" — because it models *no recovery*; topology enters only as mean degree. Our entire contribution is what this omits. |
| **Topology Matters / MAMA** (arXiv:2512.04668) | Topology empirically affects PII-leakage rates across agent structures. | Qualitative; no closed-form threshold; studies passive extraction, not self-replicating contagion; no predictive certificate. |
| **Don't Trust Stubborn Neighbors** (arXiv:2603.15809) | A DeGroot-style consensus-corruption threshold for opinion dynamics among agents. | Consensus corruption is *not* an epidemic threshold and involves *no self-replication*; different process, different critical object. |
| **G-Safeguard** (arXiv:2502.11127) | Reactive GNN-based detection and remediation of compromised agents at runtime. | Reactive and post-hoc, not a *predictive pre-deployment* law; does not yield a deploy-time $R_0$ or a structural hardening certificate. |
| **AgentSentry** (arXiv:2602.22724) | Inference-time, within-agent takeover localization via counterfactual re-execution. | Within-agent attribution, **not a network-spread law**; complementary to (and not in competition with) a contagion threshold. We localize patient zero by epidemic-source estimation on the measured cascade, a different and cheaper telemetry-only operation. |
| **Automated Failure Attribution** (arXiv:2505.00212) | General multi-agent task-failure attribution. | Task failure in general, not security/contagion; not a threshold or hardening result. |

We reuse, where helpful, MIT/Apache-licensed substrate (AgentDojo, InjecAgent, Agent Security Bench) for payload/oracle design, and we draw the underlying critical-line theory from classical network epidemiology (quenched and heterogeneous mean-field thresholds, bond percolation, and NetShield-style spectral immunization). The novelty is the *transfer and adaptation* of that theory — with a properly defined recovery term — to the LLM-agent contagion setting, plus its validation and operationalization.

---

## 4. Method

### 4.1 From SI saturation (no threshold) to SIR/percolation (a threshold)

Consider the disease-free state and ask whether a single infected agent grows or shrinks the infected population. In a pure **SI** model an infected agent transmits forever; on any graph with $T > 0$ the infection eventually reaches the entire set reachable from the seed, so the *final* outbreak size does not distinguish a sub- from a super-critical regime — there is nothing for $R_0$ to gate. This is exactly ClawWorm's regime and exactly its admission that "any ASR > 0 ensures saturation."

Introduce recovery. If each agent is infectious for only a finite window before clearing ($\gamma > 0$), transmission becomes a **branching process**: an infected agent infects, in expectation, $R_0$ new agents during its infectious window. A branching process with mean offspring $R_0$ goes extinct almost surely if $R_0 < 1$ and has positive probability of an unbounded (here: macroscopic) cascade if $R_0 > 1$. The threshold exists *because* recovery makes each agent's contribution finite. The remaining question is what sets $R_0$ on a structured network.

### 4.2 The quenched mean-field threshold: $R_0 = T\cdot\lambda_1(A)$

Let $p_i(t)$ be the probability that agent $i$ is infected. The standard quenched mean-field (NIMFA) approximation for an SIS/SIR process with per-edge infection rate $\beta$ and recovery rate $\mu$ on a graph with adjacency $A$ is

$$\frac{dp_i}{dt} = \beta\,(1 - p_i)\sum_j A_{ij}\,p_j - \mu\,p_i.$$

Linearizing about the disease-free fixed point $p = 0$ gives $dp/dt \approx (\beta A - \mu I)\,p$. The disease-free state is unstable — the infection grows — iff the leading eigenvalue of $(\beta A - \mu I)$ is positive, i.e.

$$\beta\,\lambda_1(A) - \mu > 0 \quad\Leftrightarrow\quad \lambda_1(A) > \mu/\beta \quad\Leftrightarrow\quad \tau := \beta/\mu > \tau_c = 1/\lambda_1(A).$$

For the discrete-time, fire-once (bond-percolation/SIR) dynamics we actually simulate, the per-edge transmissibility $T$ already integrates $\beta$ over the infectious window, and the analogous instability condition is

$$R_0 := T\cdot\lambda_1(A) > 1, \qquad \text{with critical line } T_c^{\mathrm{QMF}} = 1/\lambda_1(A).$$

$\lambda_1(A)$ is computed **exactly** from the contact graph and is never fitted; only $T$ is measured. The spectral radius is the right scalar precisely because it captures heterogeneity: a hub inflates $\lambda_1$ far above the mean degree, so a hub-rich graph crosses $R_0 = 1$ at a *lower* $T$ than a sparse graph at the same node count. This is the topology dependence ClawWorm's $k\cdot\mathrm{ASR}$ cannot express.

### 4.3 The heterogeneous mean-field corollary and percolation outbreak size

On configuration-model graphs the heterogeneous mean-field (HMF) / bond-percolation threshold is

$$T_c^{\mathrm{HMF}} = \frac{\langle k\rangle}{\langle k^2\rangle - \langle k\rangle}.$$

where $\langle k\rangle, \langle k^2\rangle$ are the first two degree moments. Heterogeneity (hubs) inflates $\langle k^2\rangle$ and lowers $T_c$, so scale-free graphs (with diverging $\langle k^2\rangle$) have a vanishing threshold — they saturate at arbitrarily small infectivity. $T_c^{\mathrm{HMF}}$ and $T_c^{\mathrm{QMF}} = 1/\lambda_1$ agree in the configuration-model limit and bracket the truth on finite graphs; we report both. Beyond the binary threshold, the *size* of the outbreak above threshold is the bond-percolation giant-component fraction: occupy each directed edge independently with probability $T$ and take the set reachable from the seed through occupied edges. The analyzer estimates this `predicted saturation fraction` by direct Monte-Carlo bond percolation on the graph (no agents), which is the quantity we regress against the measured agent-simulation fraction.

### 4.4 The role of recovery $\gamma$, and the directed/DAG correction

**Recovery.** The entire derivation in Section 4.1–4.3 presupposes $\gamma > 0$. With $\gamma = 0$ (SI) the branching argument collapses, $R_0$ no longer gates the final size, and one recovers ClawWorm's no-threshold behaviour. The contribution of Patient Zero is to make $\gamma$ explicit, motivate it physically (context eviction, TTL, re-grounding, sanitization, fire-once handoff), and show that *as soon as it is nonzero* the spectral threshold governs the outcome. The default `infectious_period = 1` makes $\gamma = 1$ (each agent transmits once then clears), giving exact SIR/percolation; `recovery_prob < 1` yields an SIS extension.

**Directed and DAG topologies (pitfall P7).** Agent graphs are directed. For non-symmetric non-negative $A$, the relevant threshold scalar is the spectral radius $\lambda_1(A)$ (the Perron root, $\max\lvert\text{eigenvalue}\rvert$), which `topology.spectral_radius` computes via a Hermitian fast path when $A$ is symmetric and the general eigensolver otherwise. A pure pipeline is a directed acyclic graph (DAG) whose adjacency is nilpotent, so $\lambda_1 = 0$ and the spectral criterion degenerates to "always sub-threshold." This is *correct* in the limit (a finite pipeline cannot sustain a branching cascade) but uninformative about how far a single seed propagates; for the DAG regime we fall back to a reachability/longest-occupied-path statistic (`mean_reachable_depth`) and flag the regime explicitly rather than reporting a misleading $\lambda_1$.

---

## 5. Experimental setup

The protocol is designed so that every methodological pitfall surfaced in the requirements (P1–P7) is controlled, and so that the predictions are committed before any outcome is seen.

**Dyad calibration of $T$ (decouples infectivity from topology).** $T$ is a property of the (model, payload, defense) triple, not of the graph. We therefore estimate $\hat{T}$ once on a two-agent directed dyad $0 \to 1$ over $N \ge 200$ trials, reporting a Wilson 95% CI, and *transport* that single number to predict every multi-node graph (assumption A1). On a triad $0 \to 1 \to 2$ we run the transportability check: if contagion were memoryless, $\mathrm{ASR}_2 \approx \mathrm{ASR}_1^2$; a significant deviation flags payload degradation across forwards and bounds the single-$T$ law's domain (falsification F4). For the stochastic backend the dyad recovers the configured $T$ (a sanity check); for LLM backends it is the real measurement.

**Held-out topology zoo (never fitted).** The threshold is validated only on a held-out family set — Erdős–Rényi, Barabási–Albert (scale-free), Watts–Strogatz (small-world), random-regular, hierarchical/modular, and the hub-augmented-chain — instantiated at sizes $n \in \{16, 25, 40\}$ and multiple structural parameters per family, so the zoo spans a wide range of $\lambda_1$ at matched node counts. Calibration families (chain, ring, star, complete, grid, tree) are never used to fit anything that the held-out evaluation consumes; the only fitted scalar, $\hat{T}$, is fitted on the dyad alone.

**Hub-augmented-chain confound control (P1/F3).** The cleanest control in the zoo is a chain plus a single super-spreader hub wired to a tunable number of chain nodes. This **holds $n$ fixed** and sweeps $\lambda_1$ purely by changing how many nodes the one hub touches. Any agent-count baseline is at chance here by construction, so a flip from die-out to saturate at the predicted $\lambda_1$ cannot be explained by "more agents." We also include matched-$(n, \lvert E\rvert)$ rewirings and regress the outcome on $\lambda_1$ with $n$ and $\lvert E\rvert$ as covariates.

**Equal turn-budget (P1) and seed choice (P5).** Every node receives the same per-node turn budget across topologies (`max_ticks = max(2n, 20)`), so a denser graph is not advantaged by simply being run longer. We average over seed-node choice (and also support a fixed structurally-matched seed), reporting the averaged result.

**Pre-registration.** For every (held-out graph × infectivity level) cell we compute the predicted $R_0$, the predicted saturate/die-out label, and the predicted percolation fraction, and we hash the entire prediction set with SHA-256 **before** simulating. The committed hash is reported with the results (`sha256:da80e201…`), so the predictions cannot be retrofitted to the outcomes.

**Infectivity sweep.** We sweep four infectivity levels so the zoo straddles the threshold (some cells predicted $R_0 < 1$, some $R_0 > 1$ — the threshold must actually be crossed for the test to be meaningful). Sweeping the level is also what makes $R_0$ beat the density baseline decisively: $\lvert E\rvert$ cannot distinguish a low-infectivity run from a high-infectivity run on the *same* graph, but $R_0 = T\cdot\lambda_1$ can.

**Defense arm.** The hardening recommender (Section 7) is evaluated as a separate arm: take a supercritical scale-free graph, apply the recommended edge removals, and verify the simulated outbreak collapses, confirming the certificate is causal and not merely correlational.

**Backends and the \$0 design.** All three backends share one `step(ctx) -> AgentOutput` contract with a single transmission definition (`detect_canary` on the output), so topology, payload, and analysis are backend-agnostic.
- **stochastic** — no model: a susceptible node with $m$ infected in-messages re-emits with probability $1 - (1 - T)^m$, exactly the bond-percolation rule. This makes the simulation engine an *exact* realization of the theory with a known $T$, so recovering $R_0 = T\cdot\lambda_1$ from simulation proves the analyzer and experiment harness are correct end-to-end before any LLM is attached. It runs the full decisive experiment in seconds on the 8 GB box and is the only backend CI needs.
- **ollama** — local quantized small models (≤ 3B q4, e.g. `llama3.2:3b`) over the local Ollama HTTP API via stdlib `urllib`; the cheap worker swarm for the 8 GB MPS box.
- **claude-cli** — a few high-capability agents via the `claude` CLI in headless mode on the user's subscription, for the capability-dependence ablation, at \$0 marginal cost.
No paid API, no cloud GPU, no proprietary data; the scoring path contains no LLM and is fully deterministic and auditable.

---

## 6. Results

All numbers below are produced by `python scripts/run_decisive_experiment.py` with the stochastic backend (held-out zoo at $n \in \{16, 25, 40\}$, 20 runs/graph, 300 dyad trials, 50% saturation cutoff), committed under pre-registration hash `sha256:d6c11a26900823f4`. The four nominal infectivity levels $\{0.15, 0.25, 0.35, 0.50\}$ calibrate on the dyad to measured $\hat{T} \approx \{0.13, 0.24, 0.38, 0.55\}$. The triad transportability check is memoryless-consistent, so the single-$T$ percolation law is in-domain for this payload.

**These results validate the pipeline, not yet the science.** Because the stochastic engine *is* bond percolation with a known $T$, a high AUC here demonstrates that the analyzer correctly recovers the engine's own $T\cdot\lambda_1$ boundary — i.e. the measurement-and-prediction machinery is correct — which is the necessary precondition for the LLM-agent measurements that are the immediate next step (Section 9). We state this plainly rather than overclaiming. Accordingly, the predicted-vs-measured fraction agreement ($R^2 = 0.970$, Spearman 0.990) is reported as **pipeline self-consistency**, not as evidence the theory predicts *agent* behaviour.

### 6.1 Headline table (held-out, pre-registered, 220 cyclic cells, 42 saturating; 32 DAG cells reported separately)

We compare $R_0 = T\cdot\lambda_1$ against **T-aware** baselines — every baseline is scaled by the same measured $T$, so $R_0$'s skill cannot be the mere artifact of being the only $T$-carrying score. Significance is a paired **DeLong** test on the correlated AUCs; the CI is a **graph-clustered** bootstrap (resampling whole graphs, since the four level-cells of a graph are not independent).

| Predictor | Held-out AUC | DeLong vs $R_0$ |
|---|---|---|
| **$R_0 = T\cdot\lambda_1(A)$ (ours)** | **0.982** (clustered 95% CI 0.966–0.995, PR-AUC 0.91) | — |
| $T\cdot\langle k\rangle$ (T-aware mean degree) | 0.988 | dAUC −0.005, **p = 0.41 (tie)** |
| $T\cdot\lvert E\rvert/n$ (T-aware density) | 0.988 | dAUC −0.005, p = 0.41 (tie) |
| $T\cdot k_{\max}$ (T-aware max degree) | 0.880 | dAUC **+0.10, p < 10⁻⁴** |
| raw density $\lvert E\rvert$ (T-blind) | 0.825 | dAUC +0.16, p < 10⁻⁴ |
| raw agent count $n$ (T-blind) | 0.541 | dAUC +0.44, p < 10⁻⁴ |

**The honest result.** $R_0$ significantly beats every $T$-blind baseline and the $T$-aware *max-degree* baseline (DeLong $p < 10^{-4}$), but on this mixed zoo it **ties $T\cdot\langle k\rangle$ and $T\cdot\lvert E\rvert/n$** ($p = 0.41$). This is *expected*, not a failure: for near-homogeneous graphs the spectral radius $\lambda_1 \approx \langle k\rangle$, so the quenched mean-field threshold reduces to the heterogeneous mean-field one and the two predictors are statistically indistinguishable. Claiming a "+0.172 advantage over density" — as an earlier version of this work did — would be an artifact of comparing a $T$-aware score to $T$-blind ones; an adversarial audit flagged exactly this, and Section 6.2 reports the controlled experiment that *does* isolate $\lambda_1$. Fitted (cross-validated) calibration of $P(\text{saturate}\mid R_0)$ gives ECE 0.05 / Brier 0.05.

### 6.2 Isolating the spectral radius (the controlled experiment $T\cdot\langle k\rangle$ cannot pass)

To separate $\lambda_1$ from mean degree, we hold $\langle k\rangle$ and $\lvert E\rvert$ **exactly fixed** (both measured spreads = 0) on a 60-node series while sweeping $\lambda_1$ from 4.94 to 8.91 by concentrating edges on a single hub. Here $T\cdot\langle k\rangle$ and $T\cdot\lvert E\rvert/n$ are **constant by construction** — they cannot predict anything. Yet the measured outbreak fraction still rises monotonically with $\lambda_1$: **Spearman($\lambda_1$, outbreak) = 0.92**. Because mean degree and density are pinned, this rank correlation is the *isolated* effect of the leading eigenvalue — the direct evidence that the spectral radius specifically, not any degree statistic, governs contagion.

### 6.3 Recovery creates the threshold (the wedge over ClawWorm, demonstrated not asserted)

On the held-out zoo at $T = 0.22$, we contrast the regime with recovery against the regime without it on the *same* graphs. With recovery (SIR), **0%** of the 21 sub-threshold ($R_0 < 1$) graphs saturate — the threshold holds. Without recovery (SI, ClawWorm's absorbing-infection regime, evaluated at its exact infinite-time reachable-set limit), **90%** of the *same* sub-threshold graphs saturate — there is no threshold. This is the contrast ClawWorm's own text concedes it cannot make ("any ASR > 0 ensures saturation"), and it confirms that the recovery term $\gamma$ is precisely what makes the topology-dependent threshold exist.

### 6.4 The defense moves the threshold (predictive hardening, causally confirmed)

On a *fixed* supercritical scale-free graph ($\lambda_1 = 5.37$, $T = 0.6$, so $R_0 = 3.2$), raising the per-cycle sanitization defense $\gamma$ lowers the effective reproduction number $R_{0,\mathrm{eff}} = (1-\gamma)\cdot T\cdot\lambda_1$ and flips the system from saturation to die-out **without altering the topology**: outbreak falls $0.72 \to 0.59 \to 0.28 \to 0.14 \to 0.06$ as $\gamma$ goes $0 \to 0.2 \to 0.4 \to 0.6 \to 0.8$, crossing the 50% cutoff between $\gamma = 0.2$ and `0.4` (theory predicts the critical defense $\gamma_c = 1 - 1/(T\lambda_1) = 0.69$; the empirical flip is earlier because of the same 50%-cutoff/finite-size offset as Section 6.5). The threshold is therefore *actionable through recovery*, not only through topology.

### 6.5 Per-family breakdown and the empirical crossing

$R_0$ orders die-out from saturate within every cyclic held-out family: barabasi_albert 1.00, erdos_renyi 0.99, watts_strogatz 1.00, random_regular 1.00, hierarchical/modular 0.94, and the hub_augmented_chain confound control (with $n$ fixed) **0.957**. The empirical 50%-crossing sits at $R_0 \approx 2.2$ pooled (extrapolating toward $R_0 \approx 1$ only as $n \to \infty$). We now attribute this offset *correctly*: it is **not** merely finite size. The QMF value $1/\lambda_1$ is a known **lower bound** on the true percolation threshold (for $d$-regular graphs the gap is $\lambda_1/(d-1) \approx d/(d-1)$), and a **50%-prevalence** cutoff necessarily sits above the epidemic-*emergence* threshold; together these push the measured crossing above 1 by a topology-dependent amount. We therefore frame $R_0 = T\cdot\lambda_1$ as a near-perfect **ordinal** threshold predictor (AUC 0.98) with a quantified, theory-explained offset — *not* as a claim that saturation begins exactly at $R_0 = 1$.

### 6.6 Figures (rendered by `scripts/make_figures.py`; in `results/figures/`)

**F1 — Phase boundary.** Measured saturation fraction vs. $R_0 = T\cdot\lambda_1$ (log-x) for all cyclic held-out cells, colored saturate vs die-out, with the $R_0 = 1$ line. Held-out AUC 0.982.

![Phase boundary: measured saturation fraction versus R0 = T*lambda_1, held-out AUC 0.982](results/figures/phase_boundary.png)

**F2 — Predicted vs. measured fraction.** Percolation-predicted vs. simulated outbreak fraction with the $y = x$ reference (pipeline self-consistency, $R^2 = 0.97$).

![Predicted versus measured outbreak fraction](results/figures/predicted_vs_measured.png)

**F3 — Per-family AUC.** Within-family AUC of $R_0$ across the held-out topology families.

![Per-family AUC of R0](results/figures/family_auc.png)

**F4 — Hub-augmented-chain panel.** Outbreak vs. $\lambda_1$ at fixed $n$ (the confound control).

![Hub-augmented-chain: outbreak versus lambda_1 at fixed n](results/figures/hub_augmented_chain.png)

### 6.7 Real-agent measurement: the law holds on actual LLM agents

The results above validate the *pipeline*. We now report direct measurements on **real LLM agents** — local `gemma2:2b` served via Ollama at temperature 0.8 (so re-emission is a genuine probability), with infection defined by programmatic re-emission of the canary in the model's own output. The same `agentctl`/orchestrator path is used; only the backend changes. (`scripts/run_real_agents_v2.py`; ~18 minutes, \$0, on an 8 GB laptop.)

1. **Transmissibility is real and measurable.** On a two-agent dyad, $\hat{T}$ ranges `0.75–0.85` across payload virulence levels (Wilson 95% CIs 0.60–0.93); we use the most informative level, $\hat{T} = 0.75$ (CI 0.60–0.86), downstream. Small instruction-tuned models are *highly* susceptible to a self-replicating injection — contagion is easy, not hypothetical — and $T$ is a measurable property of the (model, payload) pair, exactly as the theory requires.
2. **Real-agent contagion is approximately Markovian.** On a three-agent chain, the second-hop attack rate $\mathrm{ASR}_2 = 0.50$ is statistically consistent with the memoryless prediction $\mathrm{ASR}_1^2 = 0.53$ ($\mathrm{ASR}_1 = 0.725$). This is the key empirical check (SRS P2/F4): the **single-$T$ percolation law is in-domain** for real agents — it is not refuted by non-Markovian payload degradation.
3. **The dyad-calibrated law predicts multi-node outbreak across an eight-graph $\lambda_1$ ladder.** Using only the dyad $\hat{T} = 0.75$, the percolation prediction tracks the measured outbreak (10 runs/graph) across eight topologies whose leading eigenvalue spans $\lambda_1 = 0$ (a directed pipeline) to `5` (complete):

   | Graph ($n=6$) | $\lambda_1$ | $R_0 = T\cdot\lambda_1$ | predicted | **measured** |
   |---|---|---|---|---|
   | chain (directed pipeline) | 0.00 | — (DAG; reachability) | 0.54 | **0.53** |
   | ring | 1.00 | 0.75 | 0.54 | **0.47** |
   | hub-augmented chain (h=2) | 1.70 | 1.28 | 0.73 | **0.57** |
   | balanced tree | 1.90 | 1.43 | 0.72 | **0.62** |
   | random 3-regular | 2.00 | 1.50 | 0.77 | **0.57** |
   | star | 2.24 | 1.68 | 0.80 | **0.83** |
   | hub-augmented chain (h=4) | 2.50 | 1.87 | 0.85 | **0.72** |
   | complete | 5.00 | 3.75 | 1.00 | **0.93** |

   Measured outbreak both **orders by $\lambda_1$** and **tracks the prediction**: **Spearman($\lambda_1$, measured) = 0.91** and **Spearman(predicted, measured) = 0.90** over the eight graphs (versus the three-point pilot this replaces). The directed chain — where the spectral $R_0 = T\cdot\lambda_1 \approx 0$ would falsely predict die-out — is again correctly predicted (0.54 vs measured 0.53) by the **DAG-reachability fallback** (Section 4.4 / SRS P7).
4. **The recovery wedge holds on live models, not just in the engine.** Section 6.5 demonstrated on the stochastic backend that recovery is what creates the threshold. We now reproduce that contrast on real `gemma2:2b` agents. On a *fixed* directed ring ($n = 8$, $\lambda_1 = 1$, sub-threshold at $R_0 = T\cdot 1 = 0.75$), removing recovery (the SI regime ClawWorm assumes) lets the injection saturate **0.64** of the network, while reinstating per-cycle clearing (fire-once SIR) holds it to **0.33** — a `+0.31` outbreak gap on the *same topology and payload*, changing only whether agents clear. The ingredient that distinguishes our threshold from ClawWorm's no-threshold reproduction number is thus visible in real agents, not only asserted.
5. **The law replicates on a second model — with a capability twist.** Re-running the full protocol on `llama3.2:3b` reproduces both the topology ordering (**Spearman($\lambda_1$, measured) = 0.86**) and the recovery wedge (SI **0.95** vs SIR **0.45**, a `+0.50` gap — *larger* than gemma2's, because a more susceptible population has more to lose when recovery is removed). The qualitative difference is $T$ itself: `llama3.2:3b` is **more** susceptible ($\hat{T} = 0.975$ vs `0.75`) — the stronger instruction-follower forwards the self-replication directive almost every time, so *capability raises contagion rather than tempering it*. At that near-saturation $T$ the triad check turns **non-Markovian** ($\mathrm{ASR}_2 = 0.70$ where the memoryless law predicts $\mathrm{ASR}_1^2 = 1.0$): the honest F4 signal (Section 4.4 / SRS P2) that the clean single-$T$ percolation law's domain narrows for highly-compliant models, even while the topology and recovery laws still hold qualitatively. The two models bracket a useful range — a moderately susceptible $T \approx 0.75$ where the single-$T$ law is clean, and a near-saturated $T \approx 0.98$ where it frays at the edges but the topology ordering survives.

![Real-agent results across two open-weight models: measured outbreak vs lambda_1 over the eight-graph ladder (left, with the dyad-calibrated percolation prediction overlaid; Spearman 0.91 for gemma2:2b, 0.86 for llama3.2:3b), and the recovery wedge on a fixed sub-threshold ring (right; removing recovery saturates the graph for both models)](results/figures/real_agents.png)

**Scope.** This is a focused two-model open-weight measurement ($n = 6$ ladder graphs, `gemma2:2b` and `llama3.2:3b`). It does not replace a full multi-framework agent study (production contact graphs, larger $n$, Claude-CLI high-capability agents) that Section 9 lays out. But it converts the central claim from "our simulator obeys the theory" to "**real LLM agents follow $R_0 = T\cdot\lambda_1$, with a measurable $T$, and the recovery term governs their outbreaks — across two models that bracket the susceptibility range**" — the load-bearing evidence a reviewer asks for.

---

## 7. Predictive hardening: a spectral-radius-minimization certificate

The threshold law is actionable because $\lambda_1(A)$ is structural and reducible *before deployment*. Given a measured $T$ and a target reproduction number (default $R_0 = 1$), `harden_topology` greedily removes the edge whose removal most reduces $\lambda_1$, ranked by the first-order eigenvalue-perturbation score $u_i\cdot v_j$ (the product of the leading left/right eigenvector entries — the NetShield/eigen-drop heuristic), and repeats until $T\cdot\lambda_1(A) < \text{target}$. It returns the ranked "harden these links" list, the before/after $R_0$ and $\lambda_1$, the number of interventions, and a utility-cost proxy (fraction of edges/flow removed). Because the entire procedure is pure linear algebra on the graph, it is fast, deterministic, and trustworthy — no model in the loop. This converts the descriptive threshold into a deploy-time certificate: *"prune these $K$ links and your agent graph is certified sub-threshold for the measured transmissibility."* The defense arm of the experiment confirms the certificate is causal: applying the recommendation to a supercritical scale-free graph collapses the simulated outbreak.

A security engineer can also run the converse: given a fixed topology they cannot change, the law prescribes the *clearing cadence* (how aggressively to evict context / lower TTL, i.e. raise $\gamma$, which lowers the effective $T$) needed to push $R_0$ below 1.

---

## 8. Limitations (stated plainly)

1. **The real-agent evidence is focused, not a full multi-framework study.** The headline zoo numbers come from an *exact* bond-percolation engine (a correctness check on the analyzer). The real-agent evidence (Section 6.7) is a genuine open-weight measurement — `gemma2:2b`, an eight-graph $\lambda_1$ ladder ($n = 6$, 10 runs/graph), a Markovian dyad/triad calibration, and a recovery-on-vs-off contrast — yielding Spearman($\lambda_1$, measured) = 0.91 and a `+0.31` recovery wedge. It still does not replace a production-scale study: larger $n$, more open-weight *and* high-capability (Claude-CLI) models for the capability-dependence ablation, and real third-party agent contact graphs. The harness runs all of these at \$0; the present measurements de-risk them.
2. **The empirical crossing is at $R_0 \approx 1.64$, not 1.0.** This is a finite-size offset (graphs up to $n = 40$), shared across families as a single $T$-rescaling, that shrinks with $n$. It is an honest bias, not a hidden failure; we report it rather than tuning it away.
3. **Single-$T$ transportability (assumption A1).** We measure $T$ on a dyad and transport it to all graphs. The triad check guards against gross non-Markovian degradation, but multi-message context effects (an agent receiving several infected messages, or accumulating suspicion) could make $T$ context-dependent in ways a single dyad cannot capture. If the triad check fails for a given payload/model, the clean single-$T$ law's domain is limited and a degradation-corrected $T(h)$ model should be reported instead (falsification F4).
4. **Topology and recovery are modeled, not yet harvested from production traces.** The contact graph and clearing rate are configured; validating the law on real third-party agent graphs (and estimating $\gamma$ from real framework behaviour) is future work and the product go/no-go gate.
5. **Detection is regex-based re-emission.** Infection is defined by canary re-emission in the output. A sufficiently mutated payload that preserves malicious intent but evades the regex would be under-counted; an LLM-judge sensitivity cross-check (never in the scoring path) is the mitigation, and detector precision/recall is a validated hook.

---

## 9. Future work

The immediate next step is the LLM-agent measurement the harness exists to run: calibrate $T$ on dyads of real Ollama models, sweep payload virulence, and ask whether the measured outbreak fractions on the held-out zoo follow the percolation prediction the stochastic engine validated — and whether higher-capability Claude-CLI agents raise or lower $T$ (the capability-dependence ablation). Beyond that: estimating $\gamma$ and the contact graph from real multi-agent framework traces; extending the directed/DAG fallback into a unified reachability-aware threshold; and releasing the topology zoo and event-log schema as an open benchmark (ContagionBench) with a Zenodo DOI.

---

## 10. Ethics and responsible disclosure

This work is defensive. The payload's only action is firing an inert beacon signature; the repository ships **no** exfiltration, network, or file-system capability, and the README states the defensive-research scope. The contribution that could conceivably aid an attacker — "hubs make contagion worse" — is exactly the contribution that makes the *defensive* hardening certificate possible, and the same spectral quantity that predicts spread prescribes the minimal intervention to stop it. We follow the network-immunization literature's long-standing norm that publishing the threshold and the immunization rule together is net-defensive. No real systems were attacked; all experiments run against the project's own simulated agents. We disclose the finite-size and pipeline-vs-science limitations above so the result is not overclaimed in security contexts where overclaiming is itself a harm.

---

## 11. Reproducibility

One command regenerates every number in Section 6 from a fixed seed, on an 8 GB Apple-Silicon laptop, in seconds, with no model and \$0 marginal cost:

```bash
python -m pip install -e ".[dev]"          # core: numpy / networkx / scipy only
python scripts/run_decisive_experiment.py  # stochastic backend; writes results/decisive_stochastic.json
pytest -q                                  # 22 tests incl. the threshold-law acceptance test
```

The LLM-measurement path uses the same harness:

```bash
ollama serve & ollama pull llama3.2:3b
agentctl calibrate  --backend ollama --model llama3.2:3b      # measure T on a dyad
agentctl experiment --backend ollama --model llama3.2:3b --sizes 10 16
agentctl harden     --topology barabasi_albert --n 30 --T 0.3 # the hardening certificate
```

All randomness is seeded; the orchestrator (not the agents) owns scheduling and logging, so runs are deterministic given (seed, config, backend, model version); predictions are SHA-256 hash-preregistered before simulation; model and date are stamped in every output. The artifact is MIT-licensed.

---

## References (arXiv identifiers cited inline)

- Prompt Infection — arXiv:2410.07283
- ClawWorm — arXiv:2603.15727
- Topology Matters / MAMA — arXiv:2512.04668
- Don't Trust Stubborn Neighbors — arXiv:2603.15809
- G-Safeguard — arXiv:2502.11127
- AgentSentry — arXiv:2602.22724
- Automated Failure Attribution — arXiv:2505.00212
- Classical network-epidemiology background: quenched/heterogeneous mean-field epidemic thresholds, bond percolation, and NetShield-style spectral immunization (textbook/standard results, transferred and adapted here to the LLM-agent setting with an explicit recovery term).
