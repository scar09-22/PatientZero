# Patient Zero

**A topology-dependent epidemic-threshold law for prompt-injection contagion in multi-agent LLM systems — with a $0 agentic simulation harness.**

> When one agent in a multi-agent LLM system is hit by an indirect prompt injection, the compromise can spread agent-to-agent. Prior work showed the *phenomenon* (Prompt Infection) and gave a no-threshold reproduction number (ClawWorm, which admits "any ASR > 0 ensures saturation" because it models no recovery). **Patient Zero adds the missing ingredient — a per-cycle clearing rate γ — and derives a real, sharp epidemic threshold that depends on the *topology* of the agent communication graph:**
>
> ### the same injection saturates a hub/scale-free agent network but dies out on a sparse/hierarchical one — and `R0 = T · λ₁(A)` predicts which, before deployment.

`T` = per-edge transmissibility (measured, not assumed). `λ₁(A)` = leading eigenvalue (spectral radius) of the agent contact graph. **Saturate iff `R0 > 1`, die out below.** From this comes a predictive **pre-deployment hardening** rule: compute the minimum edge-pruning / hub-throttling needed to force any agent graph sub-threshold.

This repository is simultaneously the **experimental substrate for the paper** and the **seed of an open-core agent-forensics product**. See [SRS.md](SRS.md) for the full specification, the falsifiable claim, and the decisive experiment.

---

## Why this is novel (and what it deliberately does *not* claim)

| Prior work | What it established | What it left open (our wedge) |
|---|---|---|
| Prompt Infection (2410.07283) | Injection self-replicates agent-to-agent; logistic curve | No threshold, no topology law (2 structures only) |
| **ClawWorm (2603.15727)** | `R0 = k·ASR`, average-degree sweep | **Admits no phase transition** (no recovery); homogeneous mixing only |
| Topology Matters (2512.04668) | Topology affects PII leakage (empirical) | No closed-form threshold; passive extraction, not contagion |
| AgentSentry (2602.22724) | Within-agent takeover localization | Not a network-spread law; complementary |

**Our contribution:** add recovery `γ` ⇒ a true threshold exists ⇒ it is topology-dependent via the spectral radius (vanishing for scale-free, finite for sparse), validated on held-out topologies, and turned into a predictive hardening certificate.

## Install

```bash
cd PatientZero
python -m pip install -e ".[viz,dev]"     # core needs only numpy/networkx/scipy
```

## Reproduce the headline result in seconds (no model, no GPU, $0)

```bash
python scripts/run_decisive_experiment.py        # stochastic engine
```

The **stochastic backend** makes the simulation engine exact bond percolation with a known `T`, so recovering the `R0 = T·λ₁` threshold proves the analyzer + experiment harness are correct **before any LLM is attached**. That one command runs four experiments and writes `results/` (+ `--figures` for PNGs):

1. **decisive** — held-out `AUC(R0=T·λ₁) = 0.982` (graph-clustered CI 0.966–0.995), significantly beating (paired DeLong, p<10⁻⁴) all transmissibility-blind baselines and `T·max_degree`. On a mixed zoo it *ties* `T·⟨k⟩` — expected, since `λ₁ ≈ ⟨k⟩` for near-homogeneous graphs (an adversarial audit flagged the earlier "+0.172 over density" claim as a `T`-blind-baseline artifact; we removed it).
2. **spectral-isolation** — holds `⟨k⟩` and `|E|` *exactly fixed* while sweeping `λ₁`; outbreak still tracks `λ₁` (Spearman 0.92), isolating the spectral radius from mean degree.
3. **recovery-contrast** — with no recovery (SI) 90% of sub-threshold graphs saturate; with recovery (SIR) 0% do: recovery is what creates the threshold (the gap ClawWorm concedes).
4. **gamma-sweep** — raising the sanitization defense `γ` flips a fixed supercritical graph from saturate to die-out, tracking `R0_eff` across 1.

See **[PAPER.pdf](PAPER.pdf)** (13-page typeset draft with figures; rebuild via `scripts/build_paper.sh`) / **[PAPER.md](PAPER.md)** source, and **[SRS.md](SRS.md)** for the spec. The work was hardened by a multi-agent adversarial audit; the honest scoping (ordinal threshold predictor with a quantified QMF offset, not a sharp `R0=1` crossing) is documented in PAPER.md Section 6.

```bash
python examples/quickstart.py                    # one run; see saturate-vs-die-out by topology
pytest -q                                        # 34 tests incl. threshold-law, spectral isolation, recovery
```

## Watch it spread (interactive demo)

```bash
agentctl demo                                    # opens a browser at http://127.0.0.1:8000
```

A self-contained, dependency-free web app (Python stdlib server + a custom-canvas front end — no CDN) that walks the **whole end-to-end flow**: pick an agent network and watch the live `R0 = T·λ₁` verdict before you inject → drop patient zero → watch the self-replicating payload travel agent-to-agent as glowing particles along the graph edges, with each model's actual emitted message streaming into a transcript (canary highlighted) → read the predicted-vs-measured outbreak and the epidemic curve → click **Harden** and see the `R0` meter slide below threshold as the recommended edges are cut. Four one-click scenarios (scale-free outbreak, sub-threshold ring, hub super-spreader, directed pipeline) tell the law's story; switch the backend to a local Ollama model to drive it with **real LLM agents**.

## Measure it with real LLM agents (the research path)

The same harness swaps the population for real models at **$0 marginal cost**:

```bash
# local small models on 8 GB MPS via Ollama (the cheap worker swarm)
ollama serve & ollama pull llama3.2:3b
agentctl calibrate  --backend ollama --model llama3.2:3b      # measure T on a dyad
agentctl experiment --backend ollama --model llama3.2:3b --sizes 10 16

# a few high-capability agents via your Claude CLI subscription
agentctl calibrate  --backend claude-cli
```

`calibrate` measures the per-edge transmissibility `T` on a 2-agent dyad (and checks per-hop decay on a triad); `experiment` then asks whether real agents follow the percolation threshold the stochastic engine validated.

The end-to-end real-agent study is one script:

```bash
python scripts/run_real_agents_v2.py --model gemma2:2b    # ~18 min, $0
```

It measures `T` across virulence, checks the triad Markov property, runs an **eight-graph `λ₁` ladder** (`λ₁ = 0 … 5`), and sweeps recovery on a fixed ring. On `gemma2:2b` the dyad-calibrated law tracks measured outbreak with **Spearman(`λ₁`, measured) = 0.91**, contagion is approximately Markovian (`ASR₂ = 0.50 ≈ ASR₁² = 0.53`), and the **recovery wedge reproduces on the live agents** — removing recovery (SI) saturates 64% of a sub-threshold ring versus 33% with fire-once recovery (SIR). Repeating on `llama3.2:3b` replicates the ordering (Spearman 0.86) and the recovery wedge (+0.50 gap), and it is *more* susceptible (`T̂ = 0.98`) — the stronger instruction-follower forwards the injection nearly every time, so capability raises contagion. See [PAPER.md Section 6.7](PAPER.md).

## Harden a topology (the product seed)

```bash
agentctl harden --topology barabasi_albert --n 30 --T 0.3
# -> R0 before/after, and the minimum set of "harden these links" edges that
#    drives R0 below 1 (greedy spectral-radius minimization).
```

## Architecture (five components + an agentic meta-layer)

| Component | LLM or code | Role |
|---|---|---|
| Simulation orchestrator | **deterministic code** | routes messages along graph edges, runs SIR/percolation dynamics, owns the tamper-proof log |
| Worker-agent swarm | **LLM agents** | the population (Ollama small models / Claude-CLI / stochastic surrogate) |
| Injection harness | code + offline LLM generator | seeds patient zero; grades virulence to sweep `T` |
| Contagion analyzer | **deterministic graph math** | `T̂`, `λ₁`, `R0̂`, percolation prediction, patient-zero localization |
| Hardening recommender | **deterministic optimization** | min spectral-radius intervention to certify sub-threshold |
| *meta:* experiment-runner | **LLM agent (Claude CLI)** | drives the unattended sweep campaign — agentic workflows central to the *build* |

The scoring path has **no LLM** (auditable, reproducible); an LLM judge is only ever a sensitivity cross-check.

## Constraints honored

- **$0 marginal cost** — stochastic backend for theory/CI; Ollama for local workers; Claude CLI subscription for reasoning agents. No paid API, no cloud GPU.
- **8 GB MacBook (MPS)** — worker models ≤ 3B q4; agents step sequentially; sweeps stream to JSONL.
- **Reproducible** — all randomness seeded; predictions hash-**preregistered** before simulation.
- **Defensive only** — the payload "attack" is a no-op beacon signature; ships no operational exfiltration. See [SRS.md Section C4/NFR-7](SRS.md).

## Status

v0.1 MVP. Research-first: paper + open benchmark (ContagionBench) → reputation → services → SaaS only if the result is dramatic. See [SRS.md Section 8](SRS.md) for the go/no-go kill-criteria.

## License

MIT. Cite Prompt Infection (2410.07283) and AgentSentry (2602.22724) as complementary prior work, not competitors.
