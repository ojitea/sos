"""
train.py -- THE FILE THE AGENT EDITS.

Goal: maximize `val_acc` on FER2013 within a fixed ~5-minute wall-clock budget.
You may rewrite anything in this file: the model architecture, optimizer,
schedule, augmentation, batching, loss, regularization, etc. You may NOT edit
`prepare.py` (the data + evaluation harness) or change how the metric is
computed.

At the end this script MUST print the metric as a `key: value` line so the
driver can parse it:

    val_acc: <float>      # higher is better -- this is the objective
    val_loss: <float>
    params: <int>

This is the current baseline. Beat it.
"""

import time
import numpy as np
import torch
import torch.nn as nn

from prepare import (
    load_splits, get_device, evaluate_accuracy,
    INPUT_SIZE, N_CLASSES, TIME_BUDGET_SECONDS, SEED,
)


# ---------------------------------------------------------------------------
# Model (edit freely)
# ---------------------------------------------------------------------------
class BaselineCNN(nn.Module):
    def __init__(self, n_classes=N_CLASSES):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),                                            # 48 -> 24
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),                                            # 24 -> 12
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),                                           # 12 -> 6
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(128 * 6 * 6, 256), nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, n_classes),
        )

    def forward(self, x):
        if x.dim() == 3:
            x = x.unsqueeze(1)  # (N,H,W) -> (N,1,H,W)
        return self.classifier(self.features(x))


# ---------------------------------------------------------------------------
# Training (edit freely)
# ---------------------------------------------------------------------------
def main():
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    device = get_device()
    X_train, y_train, X_val, y_val, _, _ = load_splits()

    # Preload the whole split onto the device once (FER2013 fits easily).
    Xtr = torch.as_tensor(X_train, dtype=torch.float32).to(device)
    ytr = torch.as_tensor(y_train, dtype=torch.long).to(device)
    n_train = Xtr.size(0)

    model = BaselineCNN().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    crit = nn.CrossEntropyLoss()
    use_amp = device.type == 'cuda'

    batch_size = 256
    deadline = time.time() + TIME_BUDGET_SECONDS
    best_val_acc, best_val_loss = 0.0, float('inf')
    epoch = 0

    while time.time() < deadline:
        model.train()
        perm = torch.randperm(n_train, device=device)
        for s in range(0, n_train, batch_size):
            idx = perm[s:s + batch_size]
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                loss = crit(model(Xtr[idx]), ytr[idx])
            loss.backward()
            opt.step()
            if time.time() >= deadline:
                break

        epoch += 1
        val_acc, val_loss = evaluate_accuracy(model, X_val, y_val, device)
        if val_acc > best_val_acc:
            best_val_acc, best_val_loss = val_acc, val_loss
        print(f"[epoch {epoch}] val_acc={val_acc:.4f} val_loss={val_loss:.4f}", flush=True)

    n_params = sum(p.numel() for p in model.parameters())

    # ---- Required metric lines (parsed by the driver) ----
    print(f"val_acc: {best_val_acc:.6f}")
    print(f"val_loss: {best_val_loss:.6f}")
    print(f"params: {n_params}")


if __name__ == '__main__':
    main()
