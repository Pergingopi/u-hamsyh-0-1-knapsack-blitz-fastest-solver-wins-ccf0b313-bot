"""Exact 0/1 knapsack solver for the make.fun "0/1 Knapsack Blitz" bounty.

How the grader drives it (program/v1): one test file is mounted as
/input/<id>.in -- the only file in /input -- and the answers belong in
/output/<id>.out. Standard input is closed and standard output is never
read, so this program works purely with files. (The MAKEFUN_INPUT_DIR /
MAKEFUN_OUTPUT_DIR variables only redirect those two directories for
local testing; the grader always uses /input and /output.)

Input: a leading integer T, then for each case N and W followed by N
(weight, value) pairs. Output: one line per case, the largest total
value of a subset whose combined weight does not exceed W. The answer
is always the exact optimum, never a heuristic guess.

Per case the solver first throws away items that can never belong to
an optimum -- anything heavier than W, and anything worth exactly 0 --
then, per weight, keeps only the ``W // w`` most valuable items of
that weight (a subset holds at most that many of them, and for a
fixed count the highest values are always at least as good), and
then runs the cheapest exact engine that fits the case:
  * everything usable fits at once (total weight <= W) -> total value;
  * few items (n <= 30) and cheapest -> split meet-in-the-middle:
    Pareto-pruned subset sums of each half, joined by binary search;
  * small capacity and cheapest -> table over capacities, updated with
    list comprehensions (dp[w:] = max(dp[w:], dp[:-w] + v));
  * small total value and cheapest -> table over values, holding the
    lightest weight that reaches each value;
  * otherwise -> a sparse Pareto-frontier scan as a safety net.

Why there is no dominance filter: dropping an item just because
another item is no heavier and no less valuable is WRONG for 0/1
knapsack -- the two items can be taken together. Items (2, 10) and
(3, 10) with W = 5 have optimum 20 (take both), but the filter would
keep only one of them and answer 10. Public example ex3 shows the
same trap: (5, 50), (3, 27), (3, 27) with W = 6 has optimum 54 (both
27s), not 50. Only w > W and v == 0 are removed, which is always safe.

Standard library only, no network, deterministic.
"""

import os
import sys
from bisect import bisect_right
from heapq import merge as merge_sorted

UNREACHABLE = 10 ** 19
# A table engine is only ever built while its table stays inside this
# bound; the dispatcher below only ever picks the cheapest feasible one.
TABLE_LIMIT = 2000000
# Hard ceiling on the estimated work of a table engine. Anything above
# it is rerouted to the sparse frontier fallback instead of a table
# that would never finish in time.
WORK_CEILING = 4000000


def capacity_table(items, cap):
    """Best value reachable for every capacity up to ``cap``.

    table[c] ends up as the largest value of a subset weighing at most
    ``c``; the answer for the case is table[cap].
    """
    table = [0] * (cap + 1)
    for weight, value in items:
        # candidate[c] = table[c - weight] + value for c >= weight.
        # The comprehension reads the pre-update row -- zip pairs the
        # shifted slice with the untouched row -- before the assignment
        # lands, so each item is used at most once.
        table[weight:] = [
            old if old >= prev + value else prev + value
            for old, prev in zip(table[weight:], table)
        ]
    return table[cap]


def value_table(items, total_value, cap):
    """Lightest weight reaching every total value up to ``total_value``.

    table[x] ends up as the weight of the lightest subset worth exactly
    ``x`` (UNREACHABLE when no subset reaches it). The answer is the
    largest ``x`` whose table entry still fits inside ``cap``.
    """
    table = [UNREACHABLE] * (total_value + 1)
    table[0] = 0
    for weight, value in items:
        table[value:] = [
            old if old <= prev + weight else prev + weight
            for old, prev in zip(table[value:], table)
        ]
    return max(
        worth for worth, lightest in enumerate(table) if lightest <= cap
    )


def prune_frontier(pairs):
    """Collapse (weight, value) pairs down to their Pareto frontier.

    ``pairs`` must arrive sorted by weight. The scan keeps a pair only
    when its value beats every lighter pair seen so far, so the result
    is weight-sorted with strictly increasing values, and no kept pair
    is matched-or-beaten on both coordinates by another.
    """
    kept_w = []
    kept_v = []
    best = -1
    for weight, value in pairs:
        if value > best:
            best = value
            kept_w.append(weight)
            kept_v.append(value)
    return kept_w, kept_v


def half_frontier(half, cap):
    """Pareto-optimal subset sums of one half of the items."""
    sums = [(0, 0)]
    for weight, value in half:
        sums += [
            (sub_w + weight, sub_v + value)
            for sub_w, sub_v in sums
            if sub_w + weight <= cap
        ]
    sums.sort()
    return prune_frontier(sums)


def split_meet(items, cap):
    """Exact optimum for few items: two pruned half-frontiers joined
    by binary search."""
    cut = len(items) // 2
    left_w, left_v = half_frontier(items[:cut], cap)
    right_w, right_v = half_frontier(items[cut:], cap)
    best = 0
    for used_w, used_v in zip(left_w, left_v):
        j = bisect_right(right_w, cap - used_w) - 1
        if j >= 0:
            total = used_v + right_v[j]
            if total > best:
                best = total
    return best


def frontier_scan(items, cap):
    """Sparse frontier DP; safety net when no table engine is feasible."""
    fw = [0]
    fv = [0]
    for weight, value in items:
        shifted = [
            (x + weight, y + value)
            for x, y in zip(fw, fv)
            if x + weight <= cap
        ]
        # Both streams are weight-sorted, so a sorted merge joins them;
        # equal weights collapse to their best value, then the frontier
        # scan drops every dominated pair.
        collapsed = []
        for wgt, val in merge_sorted(zip(fw, fv), shifted):
            if collapsed and collapsed[-1][0] == wgt:
                if val > collapsed[-1][1]:
                    collapsed[-1] = (wgt, val)
            else:
                collapsed.append((wgt, val))
        fw, fv = prune_frontier(collapsed)
    return fv[-1] if fv else 0


def prepare_case(weights, values, cap):
    """Split one case into its usable items plus weight/value totals.

    Returns (items, total_weight, total_value). An item is dropped when
    it can never belong to an optimum: heavier than the capacity, or
    worth exactly nothing. (Worth exactly nothing -- not "at most
    nothing": see the dominance note in the module docstring. The
    totals still count every item that fits, worthless ones included.)
    """
    items = []
    total_weight = 0
    total_value = 0
    for weight, value in zip(weights, values):
        if weight <= cap:
            total_weight += weight
            total_value += value
            if value:
                items.append((weight, value))
    return items, total_weight, total_value


def prune_equal_weights(items, cap):
    """Keep, per weight, only the most valuable items that can fit.

    For one weight ``w`` a subset holds at most ``cap // w`` items of
    that weight, and for a fixed count of equal-weight items the
    highest values are always at least as good: swapping a
    lower-value item for an unused higher-value one of the same
    weight never changes the weight and never lowers the value. So
    per weight only the ``cap // w`` highest values can belong to an
    optimum, and the rest are dropped. This is NOT a dominance
    filter: items of different weights are never dropped against
    each other -- (2, 10) and (3, 10) with W = 5 both survive, as
    does every (3, 27) of ex3. It pays off when many items share a
    weight (a 20,000-item case with W = 60 keeps only ~280 items);
    when weights are all distinct it keeps everything and costs one
    grouping pass.
    """
    by_weight = {}
    for weight, value in items:
        bucket = by_weight.get(weight)
        if bucket is None:
            by_weight[weight] = [value]
        else:
            bucket.append(value)
    kept = []
    for weight, values in by_weight.items():
        limit = cap // weight
        if len(values) > limit:
            values.sort(reverse=True)
            values = values[:limit]
        kept.extend((weight, value) for value in values)
    return kept


def estimate_costs(count, cap, total_value):
    """Estimated work of each engine, or nothing when it is infeasible.

    Returns a dict keyed by engine id: 0 = capacity table, 1 = value
    table, 2 = split meet-in-the-middle. A table engine is feasible
    only while its whole table stays small: the rules guarantee
    n*W <= 2,000,000 or n*V <= 2,000,000 for the cases that need one,
    so the WORK_CEILING below only reroutes cases outside that
    guarantee to the frontier fallback instead of a hopelessly
    large table.
    """
    costs = {}
    work_w = count * (cap + 1)
    if cap <= TABLE_LIMIT and work_w <= WORK_CEILING:
        costs[0] = work_w
    work_v = count * (total_value + 1)
    if total_value <= TABLE_LIMIT and work_v <= WORK_CEILING:
        costs[1] = work_v
    if count <= 30:
        costs[2] = 1 << (count // 2 + 2)
    return costs


def choose_engine(costs):
    """Cheapest feasible engine id, or 3 (sparse frontier) as fallback.

    Ties resolve toward the capacity table, then the value table, then
    meet-in-the-middle, because the ids are compared in that order and
    only a strictly cheaper cost replaces the current pick.
    """
    best_id = 3
    best_cost = None
    for engine_id in (0, 1, 2):
        cost = costs.get(engine_id)
        if cost is not None and (best_cost is None or cost < best_cost):
            best_cost = cost
            best_id = engine_id
    return best_id


def solve_case(weights, values, cap):
    """Optimal total value for one case."""
    items, total_weight, total_value = prepare_case(weights, values, cap)
    if total_weight <= cap:
        # Every usable item fits at once; worthless ones add nothing.
        return total_value
    if not items:
        return 0
    # Drop equal-weight items that no optimum can use, then re-price
    # the value table on what is left: the dropped values are gone,
    # so total_value must follow the kept items, not the raw input.
    items = prune_equal_weights(items, cap)
    total_value = sum(value for _, value in items)
    engine = choose_engine(estimate_costs(len(items), cap, total_value))
    if engine == 0:
        return capacity_table(items, cap)
    if engine == 1:
        return value_table(items, total_value, cap)
    if engine == 2:
        return split_meet(items, cap)
    return frontier_scan(items, cap)


def parse_cases(numbers):
    """Yield (weights, values, capacity) per case from the flat ints."""
    if not numbers:
        return
    count = numbers[0]
    pos = 1
    for _ in range(count):
        if pos + 1 >= len(numbers):
            break
        n = numbers[pos]
        cap = numbers[pos + 1]
        pos += 2
        block = numbers[pos:pos + 2 * n]
        pos += 2 * n
        yield block[0::2], block[1::2], cap


def run_batch(data):
    """Solve a whole batch; returns the output bytes (one line per case)."""
    numbers = list(map(int, data.split()))
    lines = [
        str(solve_case(ws, vs, cap)) for ws, vs, cap in parse_cases(numbers)
    ]
    if not lines:
        return b""
    return ("\n".join(lines) + "\n").encode()


def run_file_mode(in_dir, out_dir):
    """Read the single mounted .in file, write its .out answers.

    Returns True when an input file was found and answered, False when
    the input directory holds no .in file at all.
    """
    try:
        names = sorted(
            name for name in os.listdir(in_dir) if name.endswith(".in")
        )
    except OSError:
        names = []
    if not names:
        return False
    name = names[0]
    case_id = name[:-3]
    with open(os.path.join(in_dir, name), "rb") as handle:
        data = handle.read()
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, case_id + ".out")
    with open(out_path, "wb") as handle:
        handle.write(run_batch(data))
    # The grader reads the answer file as another user in some
    # sandboxes, and the creating umask is not ours to assume: pin
    # the mode so the output is always readable at 0644.
    try:
        os.chmod(out_path, 0o644)
    except OSError:
        pass
    return True


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    if not run_file_mode(in_dir, out_dir):
        # No mounted input (local runs only; the grader always mounts one).
        sys.stdout.buffer.write(run_batch(sys.stdin.buffer.read()))


if __name__ == "__main__":
    main()
