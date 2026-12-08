# 0/1 Knapsack Blitz: Fastest Solver Wins

[![make.fun](https://make.fun/badge/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313.svg)](https://make.fun/bounty/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313)

An exact 0/1 knapsack solver in a single Python 3.13 program
(`main.py`, standard library only, no network). It answers every case
with the provably optimal total value — never a heuristic — and picks
the fastest exact method per case, because the bounty ranks passing
entries by CPU time.

## Contract

The grader mounts one test file as `/input/<id>.in` (the only file in
`/input`) and reads the answers from `/output/<id>.out`. Standard input
is closed and standard output is not read.

Input: first line `T`, then per case a line `N W`, then `N` lines
`weight value`. Output: one line per case, the maximum total value of a
subset whose total weight is at most `W`.

## Solver

Per case, after dropping items heavier than `W` and items worth `<= 0`
(both can never help):

1. **All fit** — if the usable items' total weight is `<= W`, the
   answer is their total value.
2. **Meet in the middle** (`n <= 30`) — Pareto-pruned subset sums of
   each half, combined with binary search.
3. **DP over capacities** — `dp[w:] = max(dp[w:], dp[:-w] + v)` via
   list comprehensions (C speed), when `n * (W + 1)` is cheapest.
4. **DP over values** — min weight per value, same comprehension
   shape, when `n * (V + 1)` is cheapest.
5. **Sparse Pareto-frontier DP** — fallback safety net when no table
   method is feasible.

The method is chosen per case by estimated cost, so small-`W` cases
use the capacity DP, small-value cases use the value DP, and huge-`W`
/ huge-value cases with few items use meet in the middle.

No item-dominance filter is applied: dropping an item because another
has weight `<=` and value `>=` is wrong for 0/1 knapsack (e.g. items
`(2, 10)` and `(3, 10)` with `W = 5` have optimum 20 by taking both).
The public example `ex3` proves it: `(5, 50), (3, 27), (3, 27)` with
`W = 6` has optimum 54, not 50.

## Local test

```sh
mkdir -p /tmp/knap-in /tmp/knap-out
cp <test>.in /tmp/knap-in/
MAKEFUN_INPUT_DIR=/tmp/knap-in MAKEFUN_OUTPUT_DIR=/tmp/knap-out python3 main.py
cat /tmp/knap-out/<test>.out
```

(The `MAKEFUN_INPUT_DIR` / `MAKEFUN_OUTPUT_DIR` overrides exist only
for local testing; the grader always mounts `/input` and `/output`.)

## License

MIT — see [LICENSE](LICENSE).
