"""Tests for the expert-choice conservation identity and the e^{-c} coverage floor."""
import math

import torch

from floor import (binomial_drop, measured_ec_drop, measured_tc_drop, tc_drop_law)
from routing import (conservation_residual, expert_choice_coverage,
                     occupancy_counts)

torch.set_default_dtype(torch.float64)


def test_conservation_identity_exact_any_scores():
    torch.manual_seed(1)
    for E in [8, 32, 64, 128]:
        for c in [0.5, 1.0, 1.5, 2.0]:
            for correlated in [False, True]:
                N = 512
                s = (1.5 * torch.randn(N, 1) + torch.randn(N, E) if correlated
                     else torch.randn(N, E))
                cov, slots = expert_choice_coverage(s, c)
                assert conservation_residual(cov, E, slots) == 0  # integer-exact


def test_at_capacity_one_drops_equal_redundancy():
    torch.manual_seed(2)
    E = 16
    cov, _ = expert_choice_coverage(torch.randn(1024, E), 1.0)
    R = occupancy_counts(cov, E)
    dropped = int(R[0].item())
    redundant = sum((j - 1) * int(R[j].item()) for j in range(2, E + 1))
    assert dropped == redundant  # exact at c = 1


def test_ec_drop_matches_binomial_floor():
    for c in [0.5, 1.0, 2.0]:
        emp = measured_ec_drop(c, 64, seed=2)
        assert abs(emp - binomial_drop(c, 64)) < 0.01
        assert emp <= math.exp(-c) + 0.01  # e^-c is the floor (iid sits at it)


def test_correlation_drops_strictly_more():
    iid = measured_ec_drop(1.0, 32, seed=5, correlated=False)
    corr = measured_ec_drop(1.0, 32, seed=5, correlated=True)
    assert corr > iid + 0.1  # shared component concentrates coverage, drops more
    assert corr > math.exp(-1)


def test_token_choice_drop_vanishes_while_ec_constant():
    drops = [measured_tc_drop(lam, seed=4) for lam in [16, 256, 1024]]
    assert drops[0] > drops[1] > drops[2]         # TC drop shrinks with load
    assert drops[2] < 0.02                          # vanishes
    assert abs(drops[2] - tc_drop_law(1024)) < 0.01  # matches 1/sqrt(2 pi lambda)
    # expert-choice does not move: still e^-1 at every N
    assert abs(measured_ec_drop(1.0, 16, N=1024 * 16, trials=4, seed=6) - math.exp(-1)) < 0.03


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print("ok", fn.__name__)
    print(f"\nall {len(fns)} tests passed")
