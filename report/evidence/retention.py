"""Re-score the nine reported physical intervals. Python 3.9+, standard library."""
import argparse
import csv
from collections import Counter
from decimal import Decimal
from html import escape
from pathlib import Path

HERE = Path(__file__).resolve().parent
D = Decimal


def load(path):
    with path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    index = {row["run"]: row for row in rows}
    if len(index) != len(rows):
        raise ValueError(f"Duplicate run in {path.name}")
    return index


def intervals(folder=HERE):
    raw = load(folder / "physical_runs.csv")
    later = load(folder / "physical_second_pass.csv")
    eligible = {k for k, r in raw.items() if r["spread_screen"] == "candidate_100mm_1s"}
    pending = {k for k in eligible if raw[k]["review_scope"] == "sampled_global_overview"}
    if (len(raw), len(eligible), len(pending)) != (215, 125, 113) or pending != later.keys():
        raise ValueError("The two review passes do not match the documented archive")
    for key in sorted(eligible):
        r = raw[key]
        if key in later:
            s = later[key]
            if (s["date"], s["policy_step"]) != (r["date"], r["policy_step"]):
                raise ValueError(f"Metadata mismatch at {key}")
            if s["visual_result"] != "confirmed_acquire_and_spread":
                continue
            t, gain, gap = (D(s[k]) for k in ("hold_s", "min_gain_mm", "cam_max_gap_s"))
        else:
            if r["visual_result"] != "both_acquired_and_held_in_observed_images":
                continue
            if r["native_hold_status"] != "confirmed":
                raise ValueError(f"Missing native check at {key}")
            t, gain, gap = (D(r[k]) for k in ("native_hold_s", "native_hold_min_gain_mm",
                                             "largest_camera_hold_gap_s"))
        if not (gain >= 100 and t >= 1 and 0 < gap <= t):
            raise ValueError(f"Invalid reported interval at {key}")
        yield key, r["policy_step"], t, gap


def subset(rows, seconds, max_gap):
    return [r for r in rows if r[2] >= seconds and (max_gap is None or r[3] <= max_gap)]


def chart(rows):
    """Render a horizontal duration plot with a separate column for camera coverage."""
    rows = sorted(rows, key=lambda x: -x[2])
    out = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 920 516" role="img" '
           'aria-labelledby="title description">',
           '<title id="title">Hold duration and gaps between camera frames</title>',
           '<desc id="description">Nine physical spreads. The longest recorded hold has '
           'a 2.337 second camera gap. Four holds have gaps of at most one second.</desc>',
           '<rect width="920" height="516" fill="#f7fafc"/>',
           '<g font-family="Arial, Helvetica, sans-serif" fill="#142f45">']

    def label(x, y, value, size=16, weight=400, anchor="start", color="#142f45"):
        out.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" '
                   f'text-anchor="{anchor}" fill="{color}">{escape(str(value))}</text>')

    label(25, 36, "How long did each spread last, and how often was it visible?", 23, 700)
    label(25, 63, "9 confirmed intervals  /  separation gain ≥ 100 mm  /  measured from joint telemetry", 16)
    for x, name in [(25, "Run"), (103, "DiT step"), (205, "Hold duration (s)"), (717, "Largest frame gap (s)")]:
        label(x, 99, name, 15, 700)
    for tick in range(0, 31, 5):
        x = 205 + tick * 13.5
        out.append(f'<path d="M{x} 114v326" stroke="#cfdce4"/>')
        label(x, 460, tick, 14, anchor="middle")
    for idx, (run, step, seconds, gap) in enumerate(rows):
        y = 133 + 36 * idx
        color = "#007163" if gap <= 1 else "#715337"
        label(25, y+5, run, 16, 700)
        label(103, y+5, step)
        width = float(seconds) * 13.5
        out.append(f'<rect x="205" y="{y-8}" width="{width:.3f}" height="16" rx="2" fill="{color}"/>')
        label(215+width, y+5, str(seconds))
        label(791, y+5, str(gap), 16, 700, "end", color)
        label(810, y+5, "≤ 1 s" if gap <= 1 else "> 1 s", 15, 400, color=color)
    label(25, 494, "The camera-gap test measures evidence coverage. Cloth contact between frames remains uncertain.", 16)
    return "\n".join(out + ["</g>", "</svg>", ""])


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--svg", type=Path, help="Create the duration figure at a new file path")
    args = cli.parse_args()
    rows = list(intervals())
    print("min hold (s) | max gap (s) | runs | distinct steps | repeated steps | IDs")
    for seconds in (1, 3, 5):
        for cap in (None, D("1"), D("0.5")):
            keep = subset(rows, seconds, cap)
            counts = Counter(r[1] for r in keep)
            repeats = sorted(k for k, n in counts.items() if n >= 2)
            print(seconds, cap or "any", len(keep), len(counts), ",".join(repeats) or "-",
                  " ".join(r[0] for r in keep), sep=" | ")
    if args.svg is not None:
        with args.svg.open("x", encoding="utf-8") as f:
            f.write(chart(rows))


if __name__ == "__main__":
    main()
