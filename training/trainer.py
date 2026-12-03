"""Training loop for the BiLSTM-Transformer: AdamW, early stopping on
validation AUC, LR decay on plateau, best-checkpoint restore."""

import copy
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score, f1_score

from evaluation.metrics import youden_threshold, select_threshold  # noqa: F401 (re-export)


class Trainer:
    def __init__(self, model: nn.Module, lr: float = 1e-3, weight_decay: float = 1e-4,
                 max_epochs: int = 100, patience: int = 12, batch_size: int = 128,
                 grad_clip: float = 1.0, device: str = "cpu", seed: int = 42,
                 balanced: bool = True):
        self.model = model.to(device)
        self.balanced = balanced  # weight defective samples by n_clean / n_defective
        self.lr = lr
        self.weight_decay = weight_decay
        self.max_epochs = max_epochs
        self.patience = patience
        self.batch_size = batch_size
        self.grad_clip = grad_clip
        self.device = device
        self.seed = seed
        self.history = {"train_loss": [], "val_auc": [], "val_f1": []}

    def _t(self, a, dtype=torch.float32):
        return torch.as_tensor(np.asarray(a), dtype=dtype, device=self.device)

    def fit(self, S_tr, y_tr, S_val, y_val, verbose=False):
        torch.manual_seed(self.seed)
        g = torch.Generator(device="cpu").manual_seed(self.seed)
        Xt, yt = self._t(S_tr), self._t(y_tr)
        n_pos = float((np.asarray(y_tr) == 1).sum())
        n_neg = float(len(y_tr) - n_pos)
        pos_weight = torch.tensor(n_neg / max(n_pos, 1.0) if self.balanced else 1.0,
                                  device=self.device)
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        opt = torch.optim.AdamW(self.model.parameters(), lr=self.lr,
                                weight_decay=self.weight_decay)
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5,
                                                           patience=max(2, self.patience // 3))
        y_val = np.asarray(y_val)
        best_auc, best_state, bad = -np.inf, None, 0
        n = len(Xt)
        for epoch in range(self.max_epochs):
            self.model.train()
            perm = torch.randperm(n, generator=g).to(self.device)
            tot = 0.0
            for s in range(0, n, self.batch_size):
                idx = perm[s:s + self.batch_size]
                if len(idx) < 2:
                    continue
                logits = self.model(Xt[idx])
                loss = loss_fn(logits, yt[idx])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                if self.grad_clip:
                    nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                opt.step()
                tot += float(loss) * len(idx)

            pv = self.predict_proba(S_val)
            auc = roc_auc_score(y_val, pv) if len(np.unique(y_val)) == 2 else 0.5
            f1 = f1_score(y_val, (pv >= 0.5).astype(int), zero_division=0)
            self.history["train_loss"].append(tot / n)
            self.history["val_auc"].append(float(auc))
            self.history["val_f1"].append(float(f1))
            sched.step(auc)
            if verbose:
                print(f"      epoch {epoch:3d} loss={tot / n:.4f} val_auc={auc:.4f} val_f1={f1:.4f}")

            if auc > best_auc + 1e-4:
                best_auc, bad = auc, 0
                best_state = copy.deepcopy(self.model.state_dict())
                self.best_epoch = epoch
            else:
                bad += 1
                if bad >= self.patience:
                    break
        if best_state is not None:
            self.model.load_state_dict(best_state)
        self.best_val_auc = float(best_auc)
        return self

    @torch.no_grad()
    def predict_proba(self, S, batch=8192) -> np.ndarray:
        self.model.eval()
        Xt = self._t(S)
        out = [torch.sigmoid(self.model(Xt[s:s + batch])) for s in range(0, len(Xt), batch)]
        return torch.cat(out).cpu().numpy()

    @torch.no_grad()
    def attention(self, S, batch=8192) -> np.ndarray:
        """Mean cross-attention map (K x K) over the given samples."""
        self.model.eval()
        Xt = self._t(S)
        acc, n = None, 0
        for s in range(0, len(Xt), batch):
            _, A = self.model(Xt[s:s + batch], return_attn=True)
            acc = A.sum(0) if acc is None else acc + A.sum(0)
            n += len(A)
        return (acc / n).cpu().numpy()
