"""Prepare a balanced physical pilot and summarize blinded first-attempt outcomes."""
import argparse
import csv
import random
from collections import Counter, defaultdict
from pathlib import Path


def write_table(path, fields, rows):
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def read_table(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def prepare(folder, layouts, repeats, seed):
    if repeats < 2 or repeats % 2 or len(layouts) != len(set(layouts)):
        raise ValueError("Use distinct layout IDs and a positive even number of pairs per layout.")
    rng = random.Random(seed)
    schedule = []
    for layout in layouts:
        schedule.extend((layout, first) for _ in range(repeats // 2)
                        for first in ("fusion", "linear"))
    rng.shuffle(schedule)
    ids = list(range(1, 2 * len(schedule) + 1))
    rng.shuffle(ids)
    allocation = []
    for pair, (layout, first) in enumerate(schedule, 1):
        second = "linear" if first == "fusion" else "fusion"
        for order, policy in enumerate((first, second), 1):
            allocation.append(dict(pair=pair, layout=layout, order=order, policy=policy,
                                   clip_id=f"C{ids.pop():04d}"))
    folder.mkdir(parents=True, exist_ok=False)
    write_table(folder / "operator.csv", ["pair", "layout", "order", "policy", "clip_id"], allocation)
    blind = sorted((dict(clip_id=row["clip_id"], outcome="") for row in allocation),
                   key=lambda row: row["clip_id"])
    write_table(folder / "blind.csv", ["clip_id", "outcome"], blind)


def summarize(folder):
    schedule = read_table(folder / "operator.csv")
    sheet = read_table(folder / "blind.csv")
    scores = {r["clip_id"]: r["outcome"].strip() for r in sheet}
    ids = [r["clip_id"] for r in schedule]
    if not ids or len(set(ids)) != len(ids) or len(sheet) != len(scores) or set(ids) != scores.keys():
        raise ValueError("Each scheduled clip must have exactly one blinded score row.")
    if any(v not in {"yes", "no", "unknown", "unrun"} for v in scores.values()):
        raise ValueError("Complete every row with yes, no, unknown or unrun.")
    pairs = defaultdict(dict)
    for row in schedule:
        key = (row["layout"], row["pair"])
        policy = row["policy"]
        if policy in pairs[key]:
            raise ValueError(f"Repeated policy in pair {key}")
        pairs[key][policy] = scores[row["clip_id"]]
    counts = defaultdict(Counter)
    strata = defaultdict(Counter)
    for (layout, _), pair in pairs.items():
        if set(pair) != {"fusion", "linear"}:
            raise ValueError(f"Incomplete allocation in {layout}")
        f, l = pair["fusion"], pair["linear"]
        for policy, value in pair.items():
            strata[(layout, policy)][value] += 1
        if "unrun" in (f, l):
            label = "unrun_pair"
        elif "unknown" in (f, l):
            label = "unknown_pair"
        else:
            label = {("yes", "yes"): "both", ("yes", "no"): "fusion_only",
                     ("no", "yes"): "linear_only", ("no", "no"): "neither"}[(f, l)]
        counts[layout][label] += 1
    print("layout  policy  yes  no  unknown  unrun")
    for (layout, policy), group in sorted(strata.items()):
        print(layout, policy, *(group[v] for v in ("yes", "no", "unknown", "unrun")))
    print("layout  both  fusion_only  linear_only  neither  unknown_pair  unrun_pair  paired_difference")
    fields = ("both", "fusion_only", "linear_only", "neither", "unknown_pair", "unrun_pair")
    for layout, group in sorted(counts.items()):
        scorable = sum(group[k] for k in fields[:4])
        difference = ((group["fusion_only"] - group["linear_only"]) / scorable) if scorable else None
        print(layout, *(group[k] for k in fields), "NA" if difference is None else f"{difference:.3f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    plan = modes.add_parser("prepare")
    plan.add_argument("folder", type=Path)
    plan.add_argument("--layouts", nargs="+", required=True)
    plan.add_argument("--pairs", type=int, default=4, help="Even pair count per layout")
    plan.add_argument("--seed", type=int, required=True)
    modes.add_parser("score").add_argument("folder", type=Path)
    args = parser.parse_args()
    if args.mode == "prepare":
        prepare(args.folder, args.layouts, args.pairs, args.seed)
    else:
        summarize(args.folder)
