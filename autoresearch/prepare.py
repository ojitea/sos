"""
prepare.py -- FIXED harness for the FER2013 autoresearch task.

This file mirrors the role of `prepare.py` in karpathy/autoresearch: it owns
one-time data prep plus the runtime utilities (data access + evaluation) that
define the task. **The research agent must NOT modify this file** -- it is the
ground-truth harness. The agent only edits `train.py`.

Task: maximize validation accuracy (`val_acc`) on FER2013 facial-expression
recognition. Higher is better (this is the analogue of autoresearch's
`val_bpb`, which was lower-is-better).

Run once before researching:

    uv run prepare.py     # (or: python prepare.py)

This caches a fixed, deterministic train/val/test split so every experiment is
evaluated on exactly the same data -- which is also what makes the result
comparable against the CSO search in the parent project.
"""

import os
import sys
import numpy as np

# ---------------------------------------------------------------------------
# Fixed task constants (do not change during research)
# ---------------------------------------------------------------------------
SEED = 42
INPUT_SIZE = (48, 48)
N_CLASSES = 7
VAL_FRACTION = 0.2
TIME_BUDGET_SECONDS = 300  # 5-minute wall-clock budget per experiment

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE_DIR = os.path.join(HERE, 'data_cache')
_SPLITS = ['X_train', 'y_train', 'X_val', 'y_val', 'X_test', 'y_test']


# ---------------------------------------------------------------------------
# One-time data preparation
# ---------------------------------------------------------------------------
def _build_cache():
    """Load FER2013 via the parent project's DataLoader and cache a fixed split."""
    # Reuse the single source of truth for data loading from the parent repo.
    sys.path.insert(0, os.path.dirname(HERE))
    from data import DataLoader
    from sklearn.model_selection import train_test_split

    print("Loading FER2013 (full dataset)...")
    loader = DataLoader(dataset='fer2013', subset_size=None, random_state=SEED)
    X_train_full, y_train_full, X_test, y_test = loader.load()

    X_train, X_val, y_train, y_val = train_test_split(
        X_train_full, y_train_full,
        test_size=VAL_FRACTION, random_state=SEED, stratify=y_train_full,
    )

    os.makedirs(CACHE_DIR, exist_ok=True)
    arrays = dict(X_train=X_train, y_train=y_train,
                  X_val=X_val, y_val=y_val,
                  X_test=X_test, y_test=y_test)
    for name, arr in arrays.items():
        np.save(os.path.join(CACHE_DIR, f'{name}.npy'), arr)

    print(f"Cached split to {CACHE_DIR}")
    print(f"  train={len(X_train)}  val={len(X_val)}  test={len(X_test)}")
    print(f"  input_size={INPUT_SIZE}  n_classes={N_CLASSES}")


def _cache_exists():
    return all(os.path.exists(os.path.join(CACHE_DIR, f'{n}.npy')) for n in _SPLITS)


# ---------------------------------------------------------------------------
# Runtime utilities used by train.py (the editable file)
# ---------------------------------------------------------------------------
def load_splits():
    """Return the fixed (X_train, y_train, X_val, y_val, X_test, y_test)."""
    if not _cache_exists():
        raise FileNotFoundError(
            "Data cache missing. Run `uv run prepare.py` (or `python prepare.py`) first."
        )
    return tuple(np.load(os.path.join(CACHE_DIR, f'{n}.npy')) for n in _SPLITS)


def get_device():
    import torch
    if torch.cuda.is_available():
        # Fast-math paths for the H100; no-ops elsewhere.
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        return torch.device('cuda')
    if torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


def evaluate_accuracy(model, X, y, device, batch_size=512):
    """Batched top-1 accuracy + mean cross-entropy of `model` on (X, y).

    This is the *canonical* scorer. Keep it fixed so every experiment is
    measured identically.
    """
    import torch
    import torch.nn.functional as F

    model.eval()
    Xt = torch.as_tensor(np.asarray(X), dtype=torch.float32).to(device)
    yt = torch.as_tensor(np.asarray(y), dtype=torch.long).to(device)

    correct, total_loss, n = 0, 0.0, Xt.size(0)
    use_amp = device.type == 'cuda'
    with torch.no_grad():
        for s in range(0, n, batch_size):
            xb, yb = Xt[s:s + batch_size], yt[s:s + batch_size]
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                logits = model(xb)
                loss = F.cross_entropy(logits, yb)
            total_loss += loss.item() * xb.size(0)
            correct += logits.argmax(1).eq(yb).sum().item()
    return correct / max(n, 1), total_loss / max(n, 1)


if __name__ == '__main__':
    if _cache_exists():
        print(f"Cache already present at {CACHE_DIR} (delete to rebuild).")
    else:
        _build_cache()
