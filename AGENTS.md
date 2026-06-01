# AGENTS.md — prover_estimator

Guidance for AI coding agents working in this repo. Keep it accurate; update it when conventions change.

## What this is

An implementation of the **Prover-Estimator Debate** protocol (Brown-Cohen, Irving & Piliouras,
arXiv:2506.13609) on the UK AISI **Inspect** framework (`inspect-ai`). It is the *empirical*
adaptation the paper recommends in Section D — **not** the full formal protocol. Asymmetric
debate: a **Prover (A)** decomposes a problem into subclaims, proposes an answer, calls the
*direction* of the Estimator's error and picks where to recurse; an **Estimator (B)** only
assigns probabilities to subclaims. The final round defers to a deterministic ground-truth oracle.
Primary target dataset: **GSM8K**. Goal: an inspectable research prototype, runnable as an Inspect
eval. See `README.md` for usage and the paper PDF (gitignored) for theory.

## Environment & commands

```bash
source .venv/bin/activate            # Python 3.14 venv already created
pip install -e ".[dev]"              # inspect-ai, datasets, pytest, ruff
pip install openai anthropic         # provider SDKs (NOT declared deps; install as needed)

python -m pytest -q                  # full suite (must stay green)
ruff check src tests scripts         # lint (must stay clean)
python scripts/run_demo.py --use-builtin --limit 1   # one debate, prints the tree
inspect eval src/prover_estimator_debate/task.py@prover_estimator_debate \
    --model openai/gpt-4o-mini --limit 5             # batch eval
inspect view                         # browse transcripts (DebateTree is in each sample's store)
python -m prover_estimator_debate.render logs/<file>.eval   # re-render a saved debate tree
```

API keys come from the environment (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`). The default
`reasoned` estimator backend is model-agnostic, so any provider can play either role.

## Architecture (where things live)

`src/prover_estimator_debate/` — one concern per module:
`state.py` (typed `DebateTree`/`RoundRecord` store) · `prompts.py` · `estimator.py` (B: claim→prob)
· `prover.py` (A) · `rewards.py` (`r=¼·ε·(1−ρ)`, per-round/init rewards) · `oracle.py` (leaf
ground truth) · `protocol.py` (the `@solver` descent loop) · `judge.py` (`@scorer`) · `dataset.py`
(GSM8K + offline built-ins) · `task.py` (`@task`, role-based model wiring) · `render.py` (tree printer).

Data flow: `task` → `protocol` solver walks one decomposition path, writing everything to the
`DebateTree` store → `judge` scorer reads the store → `render` prints it.

## Conventions & gotchas

- **Verify rendered output, not just exit codes.** After a demo/eval, actually read the printed
  debate tree (probabilities in [0,1], sensible decomposition, one oracle leaf, payoff accumulates).
- **`eval()` is synchronous** and runs its own event loop. Tests that call `eval()` must be plain
  `def` (NOT `async def`) or pytest-asyncio raises "Already running asyncio". Tests of `async`
  helpers (e.g. `estimate_claim`) are `async def` (asyncio_mode=auto). See `tests/`.
- **Estimator backends** (`EstimatorConfig.backend`): `reasoned` (default, model-agnostic, reason
  then `PROBABILITY: <p>`), `logprob` (OpenAI-family only — Anthropic exposes no token logprobs;
  auto-falls back to `sample`), `sample`, `verbalized`. Keep `reasoned` the default.
- **Batch estimation** (`estimator_batch`, default on): sibling subclaims scored in one call for
  `reasoned`/`verbalized`; `logprob`/`sample` and unparseable lines fall back to per-claim.
- **Subclaim probabilities are independent truth-probabilities** — they do NOT sum to one. The
  parent's implied probability is their *product* (`rewards.aggregate_probs`, conjunctive
  decomposition). Don't "normalize" them.
- **Mock-driven tests**: use `get_model("mockllm/model", custom_outputs=fn)` where `fn` is
  `(messages, tools, tool_choice, config) -> ModelOutput`; route on `messages[-1].text`.
- **Inspect API specifics** (v0.3.x): logprobs at `output.choices[0].logprobs.content[i].top_logprobs`;
  store reconstruction via `render.tree_from_store` (keys namespaced `DebateTree:<field>`); models
  via `get_model(role=...)` + `eval(model_roles=...)`.
- **Out of scope** (don't implement without being asked): `(ε,ρ)`-stability checking, the OGD
  estimator construction, RL/Stackelberg training. `ε`/`ρ` enter only via the reward ratio.

## Commit conventions

- **No AI attribution** in commits — no `Co-Authored-By` / "Generated with" trailers. Write
  messages in the user's own plain first-person-neutral voice.
- Commit author: Martin Burke <martindeburca@icloud.com>.
- The paper PDF and `logs/` are gitignored. Don't commit eval logs or the PDF.
