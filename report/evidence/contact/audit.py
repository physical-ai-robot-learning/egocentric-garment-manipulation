"""Recompute offline command rates from released counts. Python 3.8+, no dependencies."""
import csv
from math import isfinite
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def read(name):
    with (ROOT / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def first_closure(opening):
    """One-based step. A missing command is distinct from a late one."""
    return next((i for i, value in enumerate(opening, 1) if value <= 0.30), None)


def command_pass(holding, reaching, reference):
    """Reference implementation for one prediction. The CSVs contain counts only."""
    if len(holding) != 32 or len(reaching) != 32 or reference not in range(1, 33):
        raise ValueError("Expected 32 samples per jaw and a one-based reference step")
    if not all(isfinite(x) for seq in (holding, reaching) for x in seq):
        raise ValueError("Non-finite jaw opening")
    first = first_closure(reaching)
    return (max(holding) <= 0.30 and first is not None
            and abs(first - reference) <= 4 and max(reaching[first - 1:]) <= 0.30)


def self_test():
    held = [0.30] * 32
    for step, expected in [(7, False), (8, True), (12, True), (16, True), (17, False)]:
        moving = [1.] * (step - 1) + [0.] * (33 - step)
        assert command_pass(held, moving, 12) == expected
    on_time = [1.] * 11 + [0.] * 21
    assert not command_pass(held, [1.] * 32, 12)
    assert not command_pass(held, on_time[:-1] + [0.31], 12)
    assert not command_pass(held[:-1] + [0.31], on_time, 12)


def main():
    self_test()
    denom = {}
    candidates = 0
    for row in read("screen.csv"):
        counts = [int(row[k]) for k in ("empty", "uncertain", "short_24_steps",
                                         "invalid_trajectory", "valid_32_steps")]
        assert min(counts) >= 0 and sum(counts) == int(row["candidates"])
        candidates += sum(counts)
        denom[row["holding_hand"]] = counts[-1]
        assert 0 < int(row["episodes_with_valid_event"]) <= counts[-1]
    assert candidates == 222 and denom == {"left": 89, "right": 4}
    print(f"{candidates} candidates, {sum(denom.values())} eligible windows")
    for row in read("intervention.csv"):
        n = int(row["windows"]) * int(row["seeds"])
        changed = int(row["first_closure_changed_low_vs_high"])
        passes = [int(row["pass_" + m]) for m in ("low", "unmodified", "high")]
        assert all(0 <= x <= n for x in passes + [changed])
        print(row["holding_hand"], f"first closure changed in {changed}/{n}, passes {passes}")
    coverage = {}
    for row in read("regrasp_lengths.csv"):
        route = row["ik_traversal"]
        n, count = int(row["valid_action_steps"]), int(row["windows"])
        assert route in ("forward", "reverse", "none") and count > 0
        assert (n == 0 if route == "none" else 14 <= n <= 32)
        totals = coverage.setdefault(route, [0, 0, 0, 0])
        totals[0 if n == 32 else 1 if n else 2] += count
        totals[3] += n * count
    total = [sum(values) for values in zip(*coverage.values())]
    assert total == [17, 12, 20, 803] and sum(total[:3]) == 49
    for name, (full, partial, excluded, steps) in coverage.items():
        print(f"{name}: {full} full, {partial} partial, {excluded} excluded, {steps} action steps")
    print(f"Full windows: {32 * total[0]} steps, partial windows: {total[3] - 32 * total[0]}")
    print("checkpoint    left hold    right hold    balanced    5-seed balanced")
    for row in read("commands.csv"):
        rates, cells = [], []
        for repeats, suffix in [(1, ""), (5, "_5seeds")]:
            a, b = (int(row[h + "_hold_pass" + suffix]) for h in ("left", "right"))
            x, y = denom["left"] * repeats, denom["right"] * repeats
            assert 0 <= a <= x and 0 <= b <= y
            rates.append((a / x + b / y) / 2)
            cells.append(f"{a}/{x}  {b}/{y}")
        print(f"{row['checkpoint']}  {cells[0]:<22} {rates[0]:>7.1%}     {rates[1]:>7.1%}  ({cells[1]})")


if __name__ == "__main__":
    main()
