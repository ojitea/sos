# FER2013 AutoResearch

An adaptation of [karpathy/autoresearch](https://github.com/karpathy/autoresearch)
to this project's task: instead of minimizing `val_bpb` on a char-level GPT, an
autonomous agent **maximizes `val_acc`** on FER2013 by iteratively editing
`train.py`.

This lets you run a clean head-to-head:

| Approach | What searches | What it produces |
|---|---|---|
| **CSO** (parent repo, `run_cnn.py`) | Cat Swarm Optimization over a *fixed* CNN hyperparameter space | best `val_acc` found by the metaheuristic |
| **AutoResearch** (this folder) | an LLM agent editing `train.py` *freely* under a 5-min/experiment budget | best `val_acc` the agent can engineer |

Both score `val_acc` on the **same fixed split** defined here, so the numbers
are comparable.

## Files

- `prepare.py` — **fixed** harness: one-time data prep + the canonical
  data loader and evaluator. Do not edit during research.
- `train.py` — **the only file the agent edits**: model + training loop. Prints
  `val_acc: <float>` (higher = better).
- `program.md` — the research directive given to the agent.
- `pyproject.toml` — `uv` project / dependencies.

## Setup

```bash
cd autoresearch
uv sync                      # or: pip install -e .
uv run prepare.py            # one-time: caches the fixed FER2013 split
```

`prepare.py` reuses the parent project's `data.DataLoader`, so make sure
FER2013 is available (see `../download_fer2013.py`).

## Run one experiment

```bash
uv run train.py 2>&1 | tee run.log
grep "^val_acc:" run.log
```

## Run the autonomous loop

AutoResearch has no built-in agent runner — you point an agent at this folder.
Two options:

**Claude Code (recommended here):** from inside `autoresearch/`, use the loop
skill with the directive in `program.md`:

```
/loop follow the instructions in program.md: improve train.py to maximize val_acc, keep-if-better else git revert, repeat
```

(Commit a clean baseline first so reverts work: `git add -A && git commit -m "autoresearch baseline"`.)

**Codex / other agent:** open the folder and prompt it with the contents of
`program.md`.

## Notes

- The 5-minute budget is wall-clock (`TIME_BUDGET_SECONDS` in `prepare.py`);
  faster training = more epochs in the budget, not a shorter run.
- bf16 AMP + `cudnn.benchmark` are enabled for CUDA (H100) and are no-ops on
  CPU/MPS.
- Never tune against the held-out test set; it's for a single final report only.
