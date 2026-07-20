"""Expert-choice and token-choice MoE routing, and the exact conservation identity
that ties dropped tokens to redundant coverage.

Expert-choice routing (Zhou et al. 2022) has each of `E` experts select its top
`k = ceil(c * N / E)` tokens from a length-`N` sequence by that expert's routing score,
where `c` is the capacity factor. This gives perfect expert load by construction: every
expert processes exactly `k` tokens. It does not give perfect token coverage. Some
tokens are picked by no expert (dropped), others by several (redundant).

Let `R_j` be the number of tokens selected by exactly `j` experts, and `D = R_0` the
dropped count. The total number of selection slots is `E * k`, and each slot lands on
one token, so `sum_j j * R_j = E * k`, while `sum_j R_j = N`. Subtracting,

    sum_j (j - 1) R_j = E*k - N,

that is `D - sum_{j>=2} (j - 1) R_j = N - E*k`. When `c*N/E` is an integer this is
exactly `(1 - c) N`, and at `c = 1` it is exactly `0`: the number of dropped tokens
equals the total redundant over-coverage, on every forward pass, for any routing
scores. Perfect load balance hides an exactly conserved coverage deficit. Every
redundantly covered token is paid for by a dropped one. This is a degree-sum identity on
the bipartite expert-token selection graph, so it is deterministic and integer-exact,
not statistical.
"""
from __future__ import annotations

import math

import torch


def expert_choice_coverage(scores, c):
    """Coverage count per token under expert-choice top-k routing.

    scores: (N, E) routing scores. Returns (coverage: LongTensor (N,), n_slots: int),
    where coverage[i] is the number of experts that selected token i.
    """
    N, E = scores.shape
    k = math.ceil(c * N / E)
    coverage = torch.zeros(N, dtype=torch.long)
    for e in range(E):
        chosen = torch.topk(scores[:, e], k).indices
        coverage[chosen] += 1
    return coverage, E * k


def occupancy_counts(coverage, E):
    """R_j for j = 0..E: the number of tokens covered by exactly j experts."""
    return torch.tensor([(coverage == j).sum().item() for j in range(E + 1)])


def conservation_residual(coverage, E, n_slots):
    """LHS minus RHS of D - sum_{j>=2}(j-1)R_j = N - E*k. Exactly 0 for any scores."""
    R = occupancy_counts(coverage, E)
    N = int(R.sum().item())
    D = int(R[0].item())
    excess = sum((j - 1) * int(R[j].item()) for j in range(2, E + 1))
    lhs = D - excess
    rhs = N - n_slots
    return lhs - rhs


def token_choice_drops(scores, c):
    """Dropped fraction under token-choice top-1 routing with capacity k = ceil(cN/E).

    Each token picks its argmax expert; an expert over its capacity keeps its top-`k`
    tokens by gate value and drops the rest.
    """
    N, E = scores.shape
    k = math.ceil(c * N / E)
    choice = scores.argmax(1)
    dropped = 0
    for e in range(E):
        overflow = int((choice == e).sum().item()) - k
        if overflow > 0:
            dropped += overflow  # count is independent of which top-k are kept
    return dropped / N


if __name__ == "__main__":
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(1)
    print("conservation identity D - sum_{j>=2}(j-1)R_j = N - E*k is integer-exact:")
    worst = 0
    for E in [8, 32, 64, 128]:
        for c in [0.5, 1.0, 1.5, 2.0]:
            for model in ["iid", "correlated"]:
                N = 512
                s = (torch.randn(N, E) if model == "iid"
                     else 1.5 * torch.randn(N, 1) + torch.randn(N, E))
                cov, slots = expert_choice_coverage(s, c)
                worst = max(worst, abs(conservation_residual(cov, E, slots)))
    print(f"  max |residual| over all E, c, score models = {worst}  (exactly 0)")

    print("\nat c = 1 the identity says dropped tokens = redundant over-coverage exactly:")
    torch.manual_seed(2)
    s = torch.randn(1024, 16)
    cov, slots = expert_choice_coverage(s, 1.0)
    R = occupancy_counts(cov, 16)
    D = int(R[0].item())
    redun = sum((j - 1) * int(R[j].item()) for j in range(2, 17))
    print(f"  dropped D = {D}, redundant over-coverage = {redun}  (equal)")
