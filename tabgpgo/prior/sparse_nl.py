"""
Sparse nonlinear synthetic regression tasks.

Motivation (main/tabgpgo_dims_basis_corr.py): at 25 features the TabPFN-v1
prior's tasks are close to linear in the raw inputs, so a readout over raw
inputs + any basis scores about the same on them, and the prior cannot rank
bases by how they do on real sparse nonlinear sets (Spearman -0.14 at dim 25).

Generic family, not a copy of any benchmark: the target depends on a small
random subset of the features through random univariate effects and random
pairwise interactions, with random noise level.

  X:  each column N(0,1), uniform or log-normal (skewed); with prob 0.3 a
      random linear mixing correlates a block of columns.
  S:  s relevant features, s in 1..min(k, 8), skewed toward small s.
  f:  sum over a random subset of S of a_i * g_i(x_i)
      + sum over q random pairs of b_ij * h_ij(x_i, x_j),
      g ~ {linear, (x-c)^2, sin(w x + p), tanh(w x), |x-c|, exp(-(x-c)^2),
           relu(x-c), sigmoid(w (x-c))},
      h ~ {x_i x_j, sin(w x_i x_j), g(x_i) g'(x_j), max(x_i, x_j)}.
  y:  standardized f + noise with std U(0.05, 0.7) (signal std 1).

Uses the global `random`/`torch` RNG state; `generate_datasets` seeds per
dataset.
"""
import math
import random

import torch


def _column(n_rows):
    kind = random.random()
    if kind < 0.5:
        return torch.randn(n_rows)
    if kind < 0.8:
        return (torch.rand(n_rows) * 2 - 1) * math.sqrt(3)
    x = torch.exp(torch.randn(n_rows) * random.uniform(0.3, 1.0))
    return (x - x.mean()) / x.std().clamp_min(1e-8)


def _unary():
    c = random.uniform(-1, 1)
    w = random.uniform(0.5, 3)
    p = random.uniform(0, 2 * math.pi)
    return random.choice([
        lambda x: x,
        lambda x: (x - c) ** 2,
        lambda x: torch.sin(w * x + p),
        lambda x: torch.tanh(w * x),
        lambda x: torch.abs(x - c),
        lambda x: torch.exp(-(x - c) ** 2),
        lambda x: torch.relu(x - c),
        lambda x: torch.sigmoid(w * (x - c)),
    ])


def _binary():
    w = random.uniform(0.5, 3)
    g1, g2 = _unary(), _unary()
    return random.choice([
        lambda a, b: a * b,
        lambda a, b: torch.sin(w * a * b),
        lambda a, b: g1(a) * g2(b),
        lambda a, b: torch.maximum(a, b),
    ])


def _coef():
    return random.choice([-1, 1]) * random.uniform(0.5, 2.0)


def generate_dataset(n_rows, n_features):
    k = n_features
    X = torch.stack([_column(n_rows) for _ in range(k)], dim=1)
    if k > 1 and random.random() < 0.3:
        m = random.randint(2, k)
        cols = random.sample(range(k), m)
        mix = torch.eye(m) + 0.5 * torch.randn(m, m)
        block = X[:, cols] @ mix
        X[:, cols] = (block - block.mean(0)) / block.std(0).clamp_min(1e-8)

    s_max = min(k, 8)
    s = min(s_max, 1 + int(random.expovariate(1 / 2.5)))
    S = random.sample(range(k), s)
    f = torch.zeros(n_rows)
    mains = [i for i in S if random.random() < 0.8] or [S[0]]
    for i in mains:
        f = f + _coef() * _unary()(X[:, i])
    if s >= 2:
        for _ in range(random.randint(0, s - 1)):
            i, j = random.sample(S, 2)
            f = f + _coef() * _binary()(X[:, i], X[:, j])
    f = (f - f.mean()) / f.std().clamp_min(1e-8)
    y = f + random.uniform(0.05, 0.7) * torch.randn(n_rows)
    return X.float(), y.float()
