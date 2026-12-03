"""Phase 2b — DC-GAN augmentation: a class-Conditional WGAN with Gradient Penalty.

The generator G(z, y) and critic D(x, y) are MLPs (the data is tabular). The
GAN is trained on *both* classes with class-balanced mini-batches so the
generator learns the shared metric structure, then it is sampled for the
minority (defective) class until  n_min / n_maj = ratio.

Only ever called on training data (inner-train split), so synthetic samples
never encode validation or test modules.
"""

import numpy as np
import torch
import torch.nn as nn


class Generator(nn.Module):
    def __init__(self, latent_dim, out_dim, hidden=128, n_classes=2):
        super().__init__()
        self.emb = nn.Embedding(n_classes, 16)
        self.net = nn.Sequential(
            nn.Linear(latent_dim + 16, hidden), nn.BatchNorm1d(hidden), nn.LeakyReLU(0.2),
            nn.Linear(hidden, hidden * 2), nn.BatchNorm1d(hidden * 2), nn.LeakyReLU(0.2),
            nn.Linear(hidden * 2, hidden), nn.BatchNorm1d(hidden), nn.LeakyReLU(0.2),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, z, y):
        return self.net(torch.cat([z, self.emb(y)], dim=1))


class Critic(nn.Module):
    # No BatchNorm in the critic: it breaks the per-sample gradient penalty.
    def __init__(self, in_dim, hidden=128, n_classes=2):
        super().__init__()
        self.emb = nn.Embedding(n_classes, 16)
        self.net = nn.Sequential(
            nn.Linear(in_dim + 16, hidden * 2), nn.LayerNorm(hidden * 2), nn.LeakyReLU(0.2),
            nn.Linear(hidden * 2, hidden), nn.LayerNorm(hidden), nn.LeakyReLU(0.2),
            nn.Linear(hidden, 1),
        )

    def forward(self, x, y):
        return self.net(torch.cat([x, self.emb(y)], dim=1))


def _gradient_penalty(D, real, fake, y):
    eps = torch.rand(real.size(0), 1, device=real.device)
    xi = (eps * real + (1 - eps) * fake).requires_grad_(True)
    out = D(xi, y)
    grad = torch.autograd.grad(out.sum(), xi, create_graph=True)[0]
    return ((grad.norm(2, dim=1) - 1) ** 2).mean()


class CWGANGP:
    def __init__(self, data_dim, latent_dim=64, hidden=128, gp_lambda=10.0,
                 lr_g=2e-4, lr_d=2e-4, n_critic=5, device="cpu", seed=42):
        torch.manual_seed(seed)
        self.latent_dim = latent_dim
        self.gp_lambda = gp_lambda
        self.n_critic = n_critic
        self.device = device
        self.G = Generator(latent_dim, data_dim, hidden).to(device)
        self.D = Critic(data_dim, hidden).to(device)
        self.opt_g = torch.optim.Adam(self.G.parameters(), lr=lr_g, betas=(0.5, 0.9))
        self.opt_d = torch.optim.Adam(self.D.parameters(), lr=lr_d, betas=(0.5, 0.9))
        self.history = {"d_loss": [], "g_loss": []}

    def fit(self, X, y, steps=1500, batch_size=128, verbose=False):
        dev = self.device
        Xt = torch.as_tensor(X, dtype=torch.float32, device=dev)
        yt = torch.as_tensor(y, dtype=torch.long, device=dev)
        idx_by_class = [torch.where(yt == c)[0] for c in (0, 1)]
        half = max(1, batch_size // 2)

        def sample_real():
            parts = [ic[torch.randint(len(ic), (half,), device=dev)] for ic in idx_by_class]
            ii = torch.cat(parts)
            return Xt[ii], yt[ii]

        self.G.train(); self.D.train()
        for step in range(steps):
            for _ in range(self.n_critic):
                xr, yr = sample_real()
                z = torch.randn(xr.size(0), self.latent_dim, device=dev)
                with torch.no_grad():
                    xf = self.G(z, yr)
                d_loss = self.D(xf, yr).mean() - self.D(xr, yr).mean() \
                    + self.gp_lambda * _gradient_penalty(self.D, xr, xf, yr)
                self.opt_d.zero_grad(set_to_none=True)
                d_loss.backward()
                self.opt_d.step()

            _, yr = sample_real()
            z = torch.randn(yr.size(0), self.latent_dim, device=dev)
            g_loss = -self.D(self.G(z, yr), yr).mean()
            self.opt_g.zero_grad(set_to_none=True)
            g_loss.backward()
            self.opt_g.step()

            if step % 50 == 0:
                self.history["d_loss"].append(float(d_loss.detach()))
                self.history["g_loss"].append(float(g_loss.detach()))
            if verbose and step % 500 == 0:
                print(f"      GAN step {step:5d}  D={float(d_loss):+.4f}  G={float(g_loss):+.4f}")
        return self

    @torch.no_grad()
    def sample(self, n, label=1, batch=4096):
        self.G.eval()
        out = []
        for s in range(0, n, batch):
            m = min(batch, n - s)
            z = torch.randn(m, self.latent_dim, device=self.device)
            yy = torch.full((m,), label, dtype=torch.long, device=self.device)
            out.append(self.G(z, yy).cpu().numpy())
        return np.concatenate(out, axis=0) if out else np.zeros((0, self.G.net[-1].out_features))


def augment_dcgan(X, y, latent_dim=64, hidden=128, gp_lambda=10.0, lr_g=2e-4, lr_d=2e-4,
                  steps=1500, batch_size=128, n_critic=5, ratio=1.0,
                  device="cpu", seed=42, verbose=False, return_mask=False):
    """Append GAN-synthesised minority samples until n_pos / n_neg == ratio.

    Returns X_aug, y_aug (and a boolean ``is_synthetic`` mask if requested).
    """
    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y, dtype=np.int64)
    n_pos, n_neg = int((y == 1).sum()), int((y == 0).sum())
    n_new = int(round(ratio * n_neg)) - n_pos
    if n_new <= 0 or n_pos < 4 or ratio <= 0:
        mask = np.zeros(len(y), dtype=bool)
        return (X, y, mask) if return_mask else (X, y)

    gan = CWGANGP(X.shape[1], latent_dim, hidden, gp_lambda, lr_g, lr_d,
                  n_critic, device, seed)
    gan.fit(X, y, steps=steps, batch_size=batch_size, verbose=verbose)
    X_syn = gan.sample(n_new, label=1)

    # Keep synthetic modules inside the observed minority envelope.
    lo, hi = X[y == 1].min(axis=0), X[y == 1].max(axis=0)
    X_syn = np.clip(X_syn, lo, hi).astype(np.float32)

    X_aug = np.vstack([X, X_syn])
    y_aug = np.concatenate([y, np.ones(n_new, dtype=np.int64)])
    mask = np.concatenate([np.zeros(len(y), bool), np.ones(n_new, bool)])
    return (X_aug, y_aug, mask) if return_mask else (X_aug, y_aug)
