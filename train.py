"""Joint VAE + Diffusion on 2D parabola data (V6.1.5).

Trains a latent diffusion model with learnable per-dimension noise schedule
to generate noisy parabola samples. Prints training losses and final Chamfer
Distance to stdout.
"""

import argparse
import math
import time

import numpy as np
import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# Data generation
# ---------------------------------------------------------------------------

def generate_parabola(n=5000, seed=None):
    rng = np.random.default_rng(seed)
    x = rng.uniform(-2, 2, n)
    y = x ** 2 + rng.normal(0, 0.1, n)
    return np.stack([x, y], axis=1)


# ---------------------------------------------------------------------------
# Schedule utilities
# ---------------------------------------------------------------------------

def base_alpha_bar(T=1000, beta_min=1e-4, beta_max=0.02):
    return torch.cumprod(1.0 - torch.linspace(beta_min, beta_max, T), dim=0)


def make_per_dim_alpha_bar(gammas, base_ab):
    """Power-law time warp: ab_i(t) = base_ab((T-1) * (t/(T-1))^gamma_i)."""
    T = len(base_ab)
    if not torch.is_tensor(gammas):
        gammas = torch.tensor(gammas, dtype=base_ab.dtype, device=base_ab.device)
    t_norm = torch.linspace(0, 1, T, device=gammas.device)
    ab_pd = torch.zeros(T, len(gammas), device=gammas.device)
    for d, g in enumerate(gammas):
        warped = t_norm ** g * (T - 1)
        lo = warped.long().clamp(0, T - 2)
        frac = warped - lo.float()
        ab_pd[:, d] = base_ab[lo] * (1 - frac) + base_ab[lo + 1] * frac
    return ab_pd


def lgs_to_ab_all(lgs, base_ab):
    """Convert learnable log-gamma params to (T, D) alpha-bar schedule."""
    gammas = torch.exp(lgs * 2 + 1.0)
    return make_per_dim_alpha_bar(gammas, base_ab)


def get_dlambda_dt(ab_all, t):
    """VDM ELBO weight: d(log SNR)/dt via finite differences."""
    T = ab_all.shape[0]
    t_clamped = t.clamp(0, T - 2)
    ab_cur = ab_all[t_clamped]
    ab_next = ab_all[t_clamped + 1]
    dab_dt = (ab_next - ab_cur) / 0.02
    return 2 * (1 - ab_cur) / ab_cur * dab_dt


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def chamfer_distance(A, B):
    dists = torch.cdist(A, B)
    return (dists.min(dim=1).values.mean() + dists.min(dim=0).values.mean()).item()


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------

class DiffusionMLP(nn.Module):
    def __init__(self, data_dim=2, hidden=256, time_dim=64, ab_dim=None):
        super().__init__()
        self.time_dim = time_dim
        self.data_dim = data_dim
        self.ab_dim = ab_dim if ab_dim is not None else data_dim
        self.ab_proj = nn.Linear(self.ab_dim * time_dim, time_dim)
        self.net = nn.Sequential(
            nn.Linear(data_dim + time_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, data_dim),
        )

    def ab_embed(self, ab):
        half = self.time_dim // 2
        freqs = torch.exp(
            torch.linspace(0, math.log(1000), half, device=ab.device)
        )
        args = ab.unsqueeze(-1) * freqs  # (batch, D, half)
        emb = torch.cat([args.sin(), args.cos()], dim=-1)  # (batch, D, time_dim)
        return self.ab_proj(emb.reshape(ab.shape[0], -1))  # (batch, time_dim)

    def forward(self, x, ab):
        return self.net(torch.cat([x, self.ab_embed(ab)], dim=-1))


class MLPVAEEncoder(nn.Module):
    def __init__(self, data_dim=2, latent_dim=2, hidden=256, n_layers=2):
        super().__init__()
        layers = [nn.Linear(data_dim, hidden), nn.ReLU()]
        for _ in range(n_layers - 1):
            layers += [nn.Linear(hidden, hidden), nn.ReLU()]
        self.shared = nn.Sequential(*layers)
        self.head_mu = nn.Linear(hidden, latent_dim)
        self.head_logvar = nn.Linear(hidden, latent_dim)

    def forward(self, x):
        h = self.shared(x)
        return self.head_mu(h), self.head_logvar(h)

    def sample(self, x):
        mu, logvar = self.forward(x)
        std = (0.5 * logvar).exp()
        z = mu + std * torch.randn_like(std)
        return z, mu, logvar


class MLPDecoder(nn.Module):
    def __init__(self, latent_dim=2, data_dim=2, hidden=256, n_layers=2):
        super().__init__()
        layers = [nn.Linear(latent_dim, hidden), nn.ReLU()]
        for _ in range(n_layers - 1):
            layers += [nn.Linear(hidden, hidden), nn.ReLU()]
        layers.append(nn.Linear(hidden, data_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, z):
        return self.net(z)


# ---------------------------------------------------------------------------
# Sampling
# ---------------------------------------------------------------------------

@torch.no_grad()
def ddim_sample_latent(model, decoder, ab_per_dim, device, T=1000,
                       n_samples=2000, latent_dim=2, steps=32, eta=0.0):
    """DDIM in latent space, then decode to data space."""
    seq = torch.linspace(0, T - 1, steps + 1).long().to(device)
    z = torch.randn(n_samples, latent_dim, device=device)
    for i in range(steps, 0, -1):
        ab_cur = ab_per_dim[seq[i]].unsqueeze(0)
        ab_prev = ab_per_dim[seq[i - 1]].unsqueeze(0)
        if ab_cur.shape[-1] == 1:
            ab_cur = ab_cur.expand(-1, latent_dim)
            ab_prev = ab_prev.expand(-1, latent_dim)
        eps_pred = model(z, ab_cur.expand(n_samples, -1))
        z0_pred = (z - (1 - ab_cur).sqrt() * eps_pred) / ab_cur.sqrt()
        sigma = eta * ((1 - ab_prev) / (1 - ab_cur) * (1 - ab_cur / ab_prev)).sqrt()
        dir_zt = (1 - ab_prev - sigma ** 2).clamp(min=0).sqrt() * eps_pred
        z = ab_prev.sqrt() * z0_pred + dir_zt + sigma * torch.randn_like(z)
    return decoder(z)


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train(args):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    # Device
    if args.device == "auto":
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
    else:
        device = torch.device(args.device)
    print(f"device: {device}")

    T = args.T
    latent_dim = 2
    n_layers = 5

    # Data
    data_train = generate_parabola(args.n_train, seed=args.seed)
    data_test = generate_parabola(args.n_test, seed=args.seed + 1)
    data_t = torch.tensor(data_train, dtype=torch.float32, device=device)
    n = len(data_t)

    # Base schedule
    BASE_AB = base_alpha_bar(T).to(device)

    # Models
    enc = MLPVAEEncoder(2, latent_dim, args.hidden, n_layers).to(device)
    dec = MLPDecoder(latent_dim, 2, args.hidden, n_layers).to(device)
    diff = DiffusionMLP(data_dim=latent_dim, hidden=args.hidden).to(device)
    lgs = torch.zeros(latent_dim, device=device, requires_grad=True)

    total_params = (
        sum(p.numel() for p in enc.parameters())
        + sum(p.numel() for p in dec.parameters())
        + sum(p.numel() for p in diff.parameters())
        + latent_dim
    )
    print(f"total parameters: {total_params:,}")

    # torch.compile for faster forward/backward on supported backends
    if args.compile and hasattr(torch, "compile"):
        try:
            enc = torch.compile(enc)
            dec = torch.compile(dec)
            diff = torch.compile(diff)
            print("torch.compile: enabled")
        except Exception as e:
            print(f"torch.compile: skipped ({e})")
    else:
        print("torch.compile: disabled")

    opt = torch.optim.Adam(
        list(enc.parameters()) + list(dec.parameters())
        + list(diff.parameters()) + [lgs],
        lr=args.lr,
    )

    # Loss weights
    w2, w3, beta = 1.0, 1.0, 0.01

    print(f"training for {args.n_steps} steps (batch_size={args.batch_size}, lr={args.lr})")
    t0 = time.perf_counter()

    for step in range(args.n_steps):
        idx = torch.randint(0, n, (args.batch_size,), device=device)
        x0 = data_t[idx]
        t = torch.randint(0, T, (args.batch_size,), device=device)
        eps = torch.randn(args.batch_size, latent_dim, device=device)

        ab_all = lgs_to_ab_all(lgs, BASE_AB)
        ab_t = ab_all[t]

        z, mu, logvar = enc.sample(x0)
        kl = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp()).sum(-1).mean()

        # Diffusion loss (VDM ELBO)
        z_noisy = ab_t.sqrt() * z + (1 - ab_t).sqrt() * eps
        eps_pred = diff(z_noisy, ab_t)
        mse_eps = (eps_pred - eps).pow(2)
        dlambda = get_dlambda_dt(ab_all, t)
        vdm_elbo = -mse_eps * dlambda
        L2 = vdm_elbo.mean()
        snr_reg = (vdm_elbo - vdm_elbo.mean(0)).pow(2).mean()

        # Reconstruction loss
        L3 = (dec(z) - x0).pow(2).mean()

        loss = w2 * L2 + w3 * L3 + beta * kl + snr_reg

        opt.zero_grad()
        loss.backward()
        opt.step()

        if step % 500 == 0 or step == args.n_steps - 1:
            z_std = z.detach().std(0).cpu().numpy()
            lgs_np = lgs.detach().cpu().numpy()
            print(
                f"  step {step:5d}  L2={L2.item():.4f}  L3={L3.item():.4f}  "
                f"KL={kl.item():.4f}  z_std=[{z_std[0]:.4f} {z_std[1]:.4f}]  "
                f"lgs=[{lgs_np[0]:.4f} {lgs_np[1]:.4f}]"
            )

    elapsed = time.perf_counter() - t0
    print(f"training done in {elapsed:.1f}s ({args.n_steps / elapsed:.0f} steps/s)")

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------
    enc.eval()
    dec.eval()
    diff.eval()

    ab_final = lgs_to_ab_all(lgs.detach(), BASE_AB)
    samples = ddim_sample_latent(
        diff, dec, ab_final, device, T,
        n_samples=5000, latent_dim=latent_dim, steps=32,
    )
    samples_cpu = samples.cpu()
    test_ref = torch.tensor(data_test, dtype=torch.float32)
    cd = chamfer_distance(samples_cpu, test_ref)
    print(f"chamfer_distance {cd:.4f}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Train VAE+Diffusion on parabola data")
    parser.add_argument("--n-steps", type=int, default=2000, help="Training iterations")
    parser.add_argument("--batch-size", type=int, default=512, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--hidden", type=int, default=256, help="Hidden layer width")
    parser.add_argument("--T", type=int, default=1000, help="Diffusion timesteps")
    parser.add_argument("--n-train", type=int, default=5000, help="Training data points")
    parser.add_argument("--n-test", type=int, default=5000, help="Test data points")
    parser.add_argument("--device", type=str, default="auto", help="cpu, cuda, or mps")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--compile", action="store_true", default=False,
                        help="Use torch.compile (off by default; useful for large models)")
    parser.add_argument("--no-compile", dest="compile", action="store_false",
                        help="Disable torch.compile")
    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()
