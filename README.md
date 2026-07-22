# dropfloor

Expert-choice MoE routing gives perfect expert load by construction, and pays for it
with an exactly conserved coverage deficit: the number of dropped tokens equals the
total redundant over-coverage on every forward pass, and the dropped fraction sits on a
floor of `e^{-c}` that no routing score can beat. Token-choice routing, at a matched
slot budget, escapes the floor.

Expert-choice routing (Zhou et al. 2022) has each of `E` experts select its top
`k = ceil(c N / E)` tokens from a length-`N` sequence, where `c` is the capacity factor.
Every expert then processes exactly `k` tokens, so load is perfectly balanced. Coverage
is not: some tokens are picked by no expert (dropped), others by several (redundant).

## The conservation identity

Let `R_j` be the number of tokens covered by exactly `j` experts and `D = R_0` the
dropped count. Every selection slot lands on one token, so `sum_j j R_j = E k`, while
`sum_j R_j = N`. Subtracting gives

    D - sum_{j>=2} (j - 1) R_j = N - E k,

which is `(1 - c) N` when `c N / E` is an integer and exactly `0` at `c = 1`. So at
capacity one, the dropped tokens exactly equal the total redundant over-coverage: every
token an expert wastes on a second, third, ... pick is paid for by a token no expert
picks. This is a degree-sum identity on the bipartite expert-token selection graph, so
it holds for any routing scores, deterministically, to the integer. Measured over all
`E`, `c`, and score models, the residual is exactly `0`, and at `c = 1` the dropped and
redundant counts match (`372 = 372` in the example).

## The e^{-c} coverage floor

If experts selected independently, a token's coverage is `Binomial(E, c/E)` (each expert
includes it with marginal `k/N ~ c/E`), so the dropped fraction is `(1 - c/E)^E`, which
tends to `e^{-c}`. At `c = 1` that is `e^{-1} = 0.368`: expert-choice drops about 37% of
distinct tokens, independent of sequence length. Real routing scores are correlated
across experts (a token with a large generic component is attractive to many at once),
which concentrates coverage and drops strictly more. Measured: iid scores sit on the
floor (`0.362, 0.364` at `E = 32, 128`), while correlated scores drop `0.66` to `0.87`.
So `e^{-c}` is a floor, not an estimate.

## Token-choice escapes it

Token-choice top-1 routing sends each token to its argmax expert; an expert over
capacity `k` keeps its top-`k` by gate and drops the overflow. Each expert receives about
`lambda = N/E` tokens, so the expected dropped fraction is `E[(X - k)^+]/lambda` for
`X ~ Poisson(lambda)` at `k ~ lambda`, which is `~ 1/sqrt(2 pi lambda)` and vanishes as
the sequence grows. Measured: token-choice drop falls `0.094, 0.049, 0.024, 0.012` from
`lambda = 16` to `1024`, tracking `1/sqrt(2 pi lambda)`, while expert-choice stays pinned
at `e^{-1}` at every length. At a matched slot budget the drop tax is a constant for
expert-choice and a vanishing quantity for token-choice, which inverts the usual reading
that expert-choice reduces dropped tokens.

## Layout

- `routing.py`: expert-choice and token-choice routing, the occupancy counts, and the
  exact conservation identity with its zero residual.
- `floor.py`: the `Binomial(E, c/E)` occupancy, the `e^{-c}` floor, the
  correlation-drops-more measurement, and the token-choice `1/sqrt(2 pi lambda)` law.
- `test_dropfloor.py`: the integer-exact identity, drop-equals-redundancy at `c = 1`, the
  floor, correlation worsening it, and the token-choice-vanishes-while-expert-choice-
  constant crossover.

## Reproduce

```
python routing.py
python floor.py
python test_dropfloor.py
```

## Note

The expert-choice paper states that its routing gives perfect load balance and notes
qualitatively that some tokens are dropped and others over-selected, and it frames
expert-choice as reducing dropped tokens relative to token-choice. What is here is the
exact accounting: the deterministic drop-equals-redundancy conservation identity, the
`e^{-c}` coverage floor that correlation only worsens, and the matched-budget scaling
crossover where the expert-choice drop tax is a constant `e^{-c}` while the token-choice
tax vanishes as `1/sqrt(2 pi lambda)`. The independent-selection occupancy is a model;
the conservation identity is not, and neither is the measurement that correlated scores
drop strictly more than the floor. Whether a specific trained router sits at the floor or
above it is the empirical question, and the falsifier: a real checkpoint whose `c = 1`
drop fraction falls below `(1 - 1/E)^E` would break the floor.
