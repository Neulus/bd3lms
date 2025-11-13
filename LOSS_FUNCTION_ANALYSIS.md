# Loss Function Difference Analysis: BD3-LM vs Standard Diffusion

## Executive Summary

The **key difference** in BD3-LM's loss function compared to ordinary diffusion models is the **variance-reducing loss scale weighting** applied to the Evidence Lower Bound (ELBO).

## Standard Diffusion Loss

### DDPM-style Models
Standard diffusion models typically use one of these objectives:
```
L = E[||ε - ε_θ(x_t, t)||²]    # Predict noise
L = E[||x_0 - x_θ(x_t, t)||²]   # Predict clean data
```

### SEDD (Score Entropy Discrete Diffusion)
Located in `diffusion.py:854-855`:
```python
return dsigma * self._score_entropy(model_output, sigma, xt, x0)
```

The score entropy loss (lines 915-952):
```python
def _score_entropy(self, log_score, sigma, xt, x0):
    # Computes entropy-based loss for score matching
    q_ratio = 1 / expsig_minus_1[masked_indices]
    neg_term = q_ratio * log_score[words_that_were_masked]
    pos_term = score[:, non_mask_indices].sum(dim=-1)
    const = q_ratio * (q_ratio.log() - 1)
    entropy[masked_indices] += pos_term - neg_term + const
```

## BD3-LM Loss (The Key Innovation)

### Core Loss Formulation
Located in `diffusion.py:819-862` (`_forward_pass_diffusion`):

```python
# Line 826: Get loss scale from noise schedule
loss_scale, p = self.noise(t)

# Lines 857-860: Extract log probability of clean token x0
log_p_theta = torch.gather(
    input=model_output,
    dim=-1,
    index=x0[:, :, None]).squeeze(-1)

# Line 861: THE KEY DIFFERENCE
loss = loss_scale * log_p_theta
```

### The Critical Difference: `loss_scale`

The `loss_scale` is computed by the noise schedule. For the LogLinear schedule (`noise_schedule.py:85`):

```python
def compute_loss_scaling_and_move_chance(self, t):
    loss_scaling = - 1 / t
    return loss_scaling, t
```

This means:
- **t ≈ 0** (almost no noise): `loss_scale → -∞` (very large magnitude)
- **t ≈ 1** (maximum noise): `loss_scale → -1` (small magnitude)

### Mathematical Interpretation

The standard ELBO for discrete diffusion is:
```
L = E_t E_q(x_t|x_0) [ log p_θ(x_0|x_t) ]
```

BD3-LM uses an **importance-weighted ELBO**:
```
L = E_t E_q(x_t|x_t) [ w(t) · log p_θ(x_0|x_t) ]
```

where `w(t) = loss_scale(t) = -1/t` for LogLinear schedule.

### Why This Matters: Variance Reduction

The loss scale weighting is a **variance reduction technique**:

1. **Gradient Variance Problem**: In standard diffusion, different timesteps contribute different amounts of variance to the gradient estimate. Timesteps near t=0 (low noise) typically have higher variance.

2. **Optimal Weighting**: The loss_scale weights are derived to minimize the variance of the gradient estimator while maintaining an unbiased estimate of the ELBO.

3. **Empirical Validation**: The code includes variance tracking (lines 893-913, `_clipped_schedule_search`) to select optimal noise clipping intervals based on measured gradient variance.

## Additional Variance Reduction Techniques

### 1. Antithetic Sampling
Lines 777-780 in `_sample_t`:
```python
if self.antithetic_sampling:
    offset_b = torch.arange(batch_dims[0] * num_blocks, device=device) / (batch_dims[0] * num_blocks)
    offset_b = offset_b.view(batch_dims[0], num_blocks)
    _eps_b = (_eps_b / (batch_dims[0] * num_blocks) + offset_b) % 1
```

This ensures stratified sampling of timesteps across the batch to reduce variance.

### 2. Adaptive Noise Clipping
Lines 893-913 (`_clipped_schedule_search`):
```python
def _clipped_schedule_search(self):
    # Selects noise interval [eps_min, eps_max] with lowest variance
    best_var = float('inf')
    for (eps_min, eps_max), var in self.metrics.valid_vars.items():
        all_vars += agg_var.var()
        if all_vars < best_var:
            sampling_eps_min_best = eps_min
            sampling_eps_max_best = eps_max
```

During training, BD3-LM searches over different noise clipping intervals and selects the one with the lowest gradient variance.

### 3. Block-wise Loss Computation
The block structure allows computing loss per-block, which further reduces variance by:
- Allowing different timesteps per block (line 782-783)
- Enabling resampling if noise is outside target range (lines 476-500, `_resample_q_xt`)

## Special Cases

### NLL Computation (Block Size = 1)
Line 841-842:
```python
if sampling_eps_min is not None and sampling_eps_min > 0.5:
    loss_scale = - torch.ones_like(loss_scale)
```

When computing exact NLL (t=1, all tokens masked), the loss_scale is set to -1 to avoid numerical issues.

### MDLM/SEDD Compatibility
Lines 832-835:
```python
if self.mdlm_loss_scale:
    sigma, dsigma = self.noise.total_noise(t), self.noise.rate_noise(t)
    p = 1 - torch.exp(-sigma)
    loss_scale = - (dsigma / torch.expm1(sigma))
```

A compatibility mode for reproducing baseline results with different numerical precision.

## Summary of Differences

| Aspect | Standard Diffusion | BD3-LM |
|--------|-------------------|---------|
| **Base Objective** | Predict noise/score | Predict log p(x₀\|x_t) |
| **Loss Weighting** | Uniform or dsigma | Variance-optimal loss_scale |
| **Timestep Sampling** | Uniform random | Antithetic + stratified |
| **Noise Handling** | Fixed schedule | Adaptive clipping by variance |
| **Block Structure** | N/A | Per-block timesteps |

## Code Locations

- **BD3-LM Loss**: `diffusion.py:819-862` (`_forward_pass_diffusion`)
- **Loss Scale**: `noise_schedule.py:84-86` (`LogLinearNoise.compute_loss_scaling_and_move_chance`)
- **Variance Clipping**: `diffusion.py:893-913` (`_clipped_schedule_search`)
- **Antithetic Sampling**: `diffusion.py:777-780` (`_sample_t`)
- **SEDD Loss (baseline)**: `diffusion.py:915-952` (`_score_entropy`)

## Key Insight

**The exact difference is on line 861 of `diffusion.py`:**
```python
loss = loss_scale * log_p_theta
```

Where `loss_scale = -1/t` acts as a variance-reducing importance weight that gives higher weight to low-noise timesteps (where the model's predictions are more certain and gradients are more informative) and lower weight to high-noise timesteps (where predictions are harder and gradients are noisier).

This is fundamentally different from ordinary diffusion which either:
1. Uses uniform weighting across timesteps
2. Uses `dsigma` weighting (derivative of noise schedule) without variance optimization
3. Predicts noise instead of log probabilities
