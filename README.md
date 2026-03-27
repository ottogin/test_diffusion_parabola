# Test Diffusion Parabola

A self-contained experiment that trains a **Joint VAE + Diffusion model** to generate 2D parabola data. Designed as a test workload for the [qkayv](../qkayv_autoresearch/) autoresearch system.

## The Optimization Problem

**Data:** Points sampled from a noisy parabola `y = x² + noise` in 2D.

**Goal:** Learn a generative model that can produce new samples matching the parabola distribution, measured by **Chamfer Distance** between generated and held-out test samples.

**Architecture (V6.1.5 from controlled autoregression research):**

1. **VAE Encoder** maps data `x → (μ, log σ²)` to a latent space via reparameterization `z = μ + σ·ε`
2. **Diffusion Model** (epsilon-prediction MLP) learns to denoise in latent space with a **learnable per-dimension noise schedule** (`lgs` parameters that warp the base schedule differently for each latent dimension)
3. **Decoder** maps latent codes back to data space `z → x̂`

**Loss function:**
```
L = w₁·L_elbo + w₂·L_recon + β·KL + snr_reg
```
- `L_elbo`: VDM ELBO diffusion loss (weighted by d(log SNR)/dt)
- `L_recon`: Reconstruction loss `‖dec(z) - x₀‖²`
- `KL`: KL divergence `D_KL(q(z|x) ‖ N(0,I))`
- `snr_reg`: SNR regularization for schedule stability

**Key idea:** The learnable per-dimension schedule (`lgs`) allows the diffusion process to resolve different latent dimensions at different rates, creating an implicit autoregressive ordering that improves sample quality — especially with few sampling steps.

## Usage

```bash
# Install dependencies
uv sync

# Run with defaults (5000 steps)
uv run python train.py

# Quick test
uv run python train.py --n-steps 100

# Custom configuration
uv run python train.py --n-steps 10000 --lr 5e-4 --hidden 512 --batch-size 512
```

## CLI Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--n-steps` | 5000 | Training iterations |
| `--batch-size` | 256 | Batch size |
| `--lr` | 1e-3 | Learning rate |
| `--hidden` | 256 | Hidden layer width |
| `--T` | 1000 | Diffusion timesteps |
| `--n-train` | 5000 | Training data points |
| `--n-test` | 5000 | Test data points |
| `--device` | auto | `cpu`, `cuda`, or `mps` |
| `--seed` | 42 | Random seed |

## Output

Training logs losses every 500 steps. Final line prints the Chamfer Distance metric:

```
chamfer_distance 0.0234
```
