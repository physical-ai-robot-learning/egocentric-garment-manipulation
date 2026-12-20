"""Check counts for the recovery training set and paired-size replay panels."""
import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read(path):
    with (HERE / path).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def main():
    hist = read("regrasp_lengths.csv")
    lengths = [int(r["valid_action_steps"]) for r in hist for _ in range(int(r["windows"]))]
    totals = [0, 0, 0]
    groups = read("recovery_groups.csv")
    assert len({r["source"] for r in groups}) == len(groups) == 3
    for r in groups:
        full, partial, steps = [int(r[k]) for k in ("full_32", "partial", "valid_steps")]
        if r["source"] == "nov02_regrasp":
            assert len(lengths) == 49
            assert (full, partial, steps) == (lengths.count(32), sum(0 < x < 32 for x in lengths), sum(lengths))
        assert partial <= steps - full * 32 <= 31 * partial
        totals = [a + b for a, b in zip(totals, (full, partial, steps))]
    assert totals == [34, 21, 1544]
    print("Action windows:", sum(totals[:2]), "valid steps:", totals[2],
          "from partial windows:", totals[2] - totals[0] * 32)
    seen = set()
    for r in read("equal_sides.csv"):
        steps, margin, n, seeds = (int(r[k]) for k in
                                  ("steps", "tolerance_steps", "windows_per_side", "seeds"))
        assert (steps, margin, n) in {(24, 3, 5), (32, 4, 4)} and seeds == 5
        key = (r["checkpoint"], steps)
        assert key not in seen
        seen.add(key)
        print(*key, "steps")
        for side in ("left", "right"):
            fixed = int(r[side + "_fixed"])
            all_seeds = int(r[side + "_all_seeds"])
            assert 0 <= fixed <= n and fixed <= all_seeds <= fixed + n * (seeds - 1)
            print(f"  {side} holds: {fixed}/{n} fixed seed, {all_seeds}/{n * seeds} all seeds")
    assert len(seen) == 4


if __name__ == "__main__":
    main()
