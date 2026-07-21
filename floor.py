"""The expert-choice coverage floor e^{-c}, and why token-choice escapes it.

Under expert-choice routing, if the experts selected their tokens independently, a given
token's coverage count is Binomial(E, c/E): each of the `E` experts includes it with
marginal probability `k/N = ceil(cN/E)/N ~ c/E`. The dropped fraction is then

    P(coverage = 0) = (1 - c/E)^E  ->  e^{-c}  as E grows.

At capacity `c = 1` that is `e^{-1} = 0.368`: expert-choice drops about 37% of distinct
tokens and, by the conservation identity in routing.py, wastes the same fraction of its
slots on redundant re-selection, regardless of sequence length `N`. Real routing scores
are not independent across experts: tokens with a large shared, generic component are
attractive to many experts at once, which concentrates coverage and drops strictly more.
So `e^{-c}` is a floor, not an estimate.

Token-choice top-1 routing behaves oppositely. Each expert receives about `lambda = N/E`
tokens, Poisson-like, and drops only its overflow above capacity `k`. The expected
dropped fraction is `E[(X - k)^+] / lambda` for `X ~ Poisson(lambda)` at `k ~ lambda`,
which by the local central limit theorem is `~ 1 / sqrt(2 pi lambda)` and vanishes as the
sequence grows. So at a matched slot budget the drop tax is a constant `e^{-c}` for
expert-choice but a vanishing `1/sqrt(2 pi lambda)` for token-choice, inverting the
usual claim that expert-choice reduces drops.
"""
from __future__ import annotations

import math

import torch

from routing import expert_choice_coverage, token_choice_drops


def binomial_drop(c, E):
    """Independent-selection drop fraction (1 - c/E)^E, limit e^{-c}."""
    return (1.0 - c / E) ** E


def measured_ec_drop(c, E, N=4000, trials=20, seed=0, correlated=False):
    """Mean expert-choice dropped fraction over random score matrices."""
    torch.manual_seed(seed)
    drops = []
    for _ in range(trials):
        s = (1.5 * torch.randn(N, 1) + torch.randn(N, E) if correlated
             else torch.randn(N, E))
        cov, _ = expert_choice_coverage(s, c)
        drops.append((cov == 0).double().mean().item())
    return sum(drops) / len(drops)


def measured_tc_drop(lam, E=16, trials=10, seed=0):
    """Mean token-choice top-1 dropped fraction at load lambda = N/E, capacity c = 1."""
    torch.manual_seed(seed)
    N = lam * E
    drops = [token_choice_drops(torch.randn(N, E), 1.0) for _ in range(trials)]
    return sum(drops) / len(drops)


def tc_drop_law(lam):
    """Asymptotic token-choice drop fraction 1 / sqrt(2 pi lambda)."""
    return 1.0 / math.sqrt(2 * math.pi * lam)


if __name__ == "__main__":
    torch.set_default_dtype(torch.float64)
    print("expert-choice drop fraction -> (1 - c/E)^E -> e^{-c}:")
    for c in [0.5, 1.0, 2.0]:
        for E in [32, 128]:
            print(f"  c={c} E={E}: measured {measured_ec_drop(c, E, seed=2):.4f}"
                  f"   (1-c/E)^E {binomial_drop(c, E):.4f}   e^-c {math.exp(-c):.4f}")

    print("\ncorrelated scores drop strictly more than the e^{-1} floor (c=1):")
    for E in [8, 128]:
        print(f"  E={E}: correlated {measured_ec_drop(1.0, E, seed=3, correlated=True):.3f}"
              f"   vs floor e^-1 = {math.exp(-1):.3f}")

    print("\ntoken-choice drop ~ 1/sqrt(2 pi lambda) vanishes; expert-choice stays e^-1:")
    for lam in [16, 64, 256, 1024]:
        print(f"  lambda={lam}: TC measured {measured_tc_drop(lam, seed=4):.4f}"
              f"   1/sqrt(2 pi lambda) {tc_drop_law(lam):.4f}   EC e^-1 {math.exp(-1):.3f}")
