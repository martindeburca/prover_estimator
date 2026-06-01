# Prover-Estimator Debate on Inspect

A runnable, inspectable implementation of the **Prover-Estimator Debate** protocol
([Brown-Cohen, Irving & Piliouras, 2025 — arXiv:2506.13609](https://arxiv.org/abs/2506.13609);
the PDF is in this repo) built on the UK AISI [Inspect](https://inspect.aisi.org.uk) framework.

The protocol mitigates the *obfuscated-arguments problem* of recursive debate by making the
debaters **asymmetric**:

- **Prover (A)** decomposes a problem into subclaims, proposes an answer, calls the *direction*
  of the Estimator's error, and chooses which subclaim to recurse into.
- **Estimator (B)** does *one* thing: assign a probability to each subclaim.

A collects per-round reward only by correctly predicting the direction of B's estimation error;
the final round defers to a ground-truth **oracle** instead of B.

This is the **empirical adaptation** the authors recommend in the paper's Section D — it keeps the
Figure-2 *shape* (asymmetry, probability estimates, per-round consistency reward, recursion on the
worst-estimated subclaim, final-round oracle) but does **not** attempt `(ε,ρ)`-stability checking or
the online-gradient-descent estimator construction (those are theoretical constructs, not runnable
on real LLMs).

## Install

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

Set an API key for the model(s) you use, e.g. `export OPENAI_API_KEY=...` /
`export ANTHROPIC_API_KEY=...`.

## Run a single debate (the prototype entry point)

```bash
python scripts/run_demo.py --use-builtin \
    --prover openai/gpt-4o-mini --estimator openai/gpt-4o-mini
```

This runs one debate and prints the full decomposition tree: each round's claim, the Estimator's
probabilities, A's direction call, the chosen recursion branch, and per-round + total reward.

## Run as an Inspect eval

```bash
inspect eval prover_estimator_debate.task --limit 5 \
    --model openai/gpt-4o-mini \
    --model-role prover=openai/gpt-4o-mini \
    --model-role estimator=openai/gpt-4o-mini
inspect view            # browse transcripts; the full DebateTree is in each sample's store
```

Reported metrics: `answer_correct` (top-level accuracy), `prover_payoff` (mean accumulated reward
`R`), `prover_wins` (fraction with `R > 0`).

## Estimator probability backends

Selectable via `--estimator-backend` (demo) or `estimator_backend=` (task):

- `reasoned` (default) — the Estimator reasons briefly about the claim, then commits a
  `PROBABILITY: <p>` line we parse. **Model-agnostic** and better-calibrated than a bare number,
  so any frontier model (incl. Anthropic) can play Bob. This is the default precisely because
  token logprobs are exposed by only a limited set of (often non-frontier) models.
- `logprob` — answer Yes/No, read the token logprob of "Yes". **Needs a logprob-capable model**
  (OpenAI exposes `logprobs`; **Anthropic does not**). Falls back to `sample` automatically if the
  provider returns no logprobs.
- `sample` — sample N Yes/No answers, use the fraction of "Yes".
- `verbalized` — ask for a bare probability in [0, 1], no reasoning.

With the default `reasoned` backend, **both** the Prover and Estimator can be any model. Choose
`logprob` only when you specifically want token-probability estimates and your Estimator is an
OpenAI-family model.

**Batch estimation** (on by default): the sibling subclaims of a round are scored in a *single*
Estimator call that also shows the parent claim, so the estimates are mutually consistent and the
round costs one call instead of N. It applies to the `reasoned`/`verbalized` backends; `logprob`
/`sample` fall back to per-claim calls (the Yes/No-token trick can't be batched). Disable with
`--no-batch` (demo) or `estimator_batch=False` (task). Batched subclaims are tagged
`*-batch` in the rendered tree.

## Layout

| File | Role |
|------|------|
| `state.py` | `DebateTree` / `RoundRecord` (typed Inspect store) |
| `prompts.py` | Prover & Estimator prompt templates |
| `estimator.py` | B: claim → probability (reasoned / logprob / sample / verbalized) |
| `prover.py` | A: propose / decompose / direction / select-recursion |
| `rewards.py` | reward ratio `r = ¼·ε·(1−ρ)`, per-round & init rewards |
| `oracle.py` | deterministic ground-truth oracle (arithmetic + gold check) |
| `protocol.py` | the `@solver` that runs the d-round descent |
| `judge.py` | the `@scorer` (correctness + protocol payoff) |
| `dataset.py` | GSM8K loader (+ built-in offline samples) |
| `task.py` | the `@task` wiring it together |
| `render.py` | pretty-printer for one debate tree |

## Out of scope

- `(ε,ρ)`-stability verification and the OGD estimator construction (theoretical; `ε`, `ρ` enter
  only via the reward ratio `r`).
- Actual RL / Stackelberg **training** of the debaters — Inspect evaluates, it does not train. The
  per-round reward signal is computed and logged so a downstream trainer could consume it.
- Datasets beyond GSM8K — the dataset layer is isolated to make that a small follow-up.
