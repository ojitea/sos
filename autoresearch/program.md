# Research directive: maximize FER2013 validation accuracy

You are an autonomous ML research agent. Your objective is to achieve the
**highest possible `val_acc`** on the FER2013 facial-expression task by
iteratively improving `train.py`.

This is the FER2013 adaptation of karpathy/autoresearch. The metric direction
is **flipped** versus the original: there the goal was to *minimize* `val_bpb`;
here you *maximize* `val_acc` (top-1 validation accuracy in `[0, 1]`).

## Rules

1. **You may only edit `train.py`.** Do not modify `prepare.py` (the data +
   evaluation harness) and do not change how the metric is computed. Do not
   install new dependencies or touch the evaluation/test split.
2. **Each experiment has a fixed ~5-minute wall-clock training budget**
   (`TIME_BUDGET_SECONDS` in `prepare.py`). Because time is fixed, optimize for
   *accuracy reachable within the budget*, not for training speed. Faster
   training simply means you fit more epochs into the same 5 minutes.
3. The objective is the **best `val_acc`** reached during the run, printed at
   the end as `val_acc: <float>`. Higher is better.
4. **Never look at or tune against the test set.** It exists only for a final
   one-off report and must not influence your edits.

## Loop

For each iteration:

1. Form a hypothesis (architecture, optimizer, LR schedule, augmentation,
   regularization, batch size, label smoothing, etc.).
2. Edit `train.py` to implement it.
3. Run it and capture the log:

   ```bash
   uv run train.py 2>&1 | tee run.log
   ```

4. Parse the result:

   ```bash
   grep "^val_acc:" run.log
   ```

5. **Keep vs discard:**
   - If `val_acc` **increased** over the previous best, commit the change
     (`git add -A && git commit -m "..."`) and treat it as the new baseline.
   - If it stayed the same or got **worse**, revert (`git checkout -- train.py`)
     and try a different idea.
   - If the run **crashes**: if it is an obvious bug, fix it; if the idea is
     fundamentally broken, abandon it and revert.
6. Repeat indefinitely without pausing to ask for direction.

## Ideas worth trying (non-exhaustive)

- Data augmentation suited to faces (random horizontal flip, small rotations,
  random crops/erasing) applied on-GPU.
- Stronger backbones that still train fast at 48×48 (residual blocks, more
  channels, global average pooling instead of a giant flatten).
- Better optimization: cosine/one-cycle LR schedule, warmup, AdamW vs SGD+momentum.
- Regularization: label smoothing, dropout/stochastic depth, weight decay tuning,
  mixup/cutmix.
- Class imbalance handling (FER2013 "disgust" is rare): class weights / sampling.
- Larger batch + AMP (bf16) to fit more steps into the 5-minute budget on the H100.

## Notes on the data

FER2013: 48×48 grayscale faces, 7 emotion classes
(`angry, disgust, fear, happy, neutral, sad, surprise`), strongly imbalanced.
A well-tuned compact CNN typically lands in the high-60s to low-70s % accuracy.
