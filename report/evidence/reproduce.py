"""Summarize released run annotations and paired hidden-marker demo errors."""
import csv
from collections import Counter
from math import isfinite
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read_rows(filename):
    with (HERE / filename).open(newline="") as stream:
        return list(csv.DictReader(stream))


def marker_errors():
    groups = read_rows("marker_groups.csv")
    assert len({(r["take"], r["demo"], r["hand"]) for r in groups}) == len(groups)
    assert len({(r["take"], r["demo"]) for r in groups}) == 30
    print("hand  demos with reference  frames  interpolation_mm  fusion_mm")
    for hand in ("left", "right"):
        usable = [r for r in groups if r["hand"] == hand and int(r["n"]) > 0]
        count = sum(int(r["n"]) for r in usable)
        estimates = []
        for field in ("original_linear_med_mm", "Cg_med_mm"):
            values = [float(r[field]) for r in usable]
            assert all(isfinite(v) and v >= 0 for v in values)
            estimates.append(sum(int(r["n"]) * v for r, v in zip(usable, values)) / count)
        assert all(abs(float(r["Cg_med_mm"]) - float(r["Cg_archived_med_mm"])) < 1e-5 for r in usable)
        print(hand, len(usable), count, *(f"{value:.5f}" for value in estimates))


def physical_counts():
    rows = read_rows("physical_runs.csv")
    assert len({row["run"] for row in rows}) == len(rows) == 215
    assert all(int(row["accepted"]) > 0 and int(row["video_frames"]) > 0 for row in rows)
    print("Recorded runs by date:", dict(sorted(Counter(row["date"] for row in rows).items())))
    print("Kinematic eligibility:", dict(Counter(row["spread_screen"] for row in rows)))
    print("Extent of image review:", dict(Counter(row["review_scope"] for row in rows)))
    print("Image evidence:", dict(Counter(row["visual_result"] for row in rows)))
    confirmed = [r for r in rows if r["native_hold_status"] == "confirmed"
                 and r["visual_result"] == "both_acquired_and_held_in_observed_images"]
    for r in confirmed:
        assert float(r["native_hold_s"]) >= 1 and float(r["native_hold_min_gain_mm"]) >= 100
        assert int(r["dual_reference_frame"]) <= int(r["hold_first_camera_frame"]) < int(r["hold_last_camera_frame"])
    print("First-pass confirmed intervals:", len(confirmed))
    dense = [r["run"] for r in confirmed if float(r["largest_camera_hold_gap_s"]) <= 1]
    print("Of those, largest inter-image gap <=1 s:", ", ".join(dense))
    review = read_rows("physical_review_counts.csv")
    outcomes = ["confirmed_endpoint", "bilateral_follow_acquisition_or_regrasp_uncertain",
                "inspected_attempt_did_not_meet", "other_indeterminate"]
    assert len(review) == 2 and int(review[0]["confirmed_endpoint"]) == len(confirmed)
    assert sum(int(g["candidates"]) for g in review) == sum(r["spread_screen"] == "candidate_100mm_1s" for r in rows)
    assert all(sum(int(g[k]) for k in outcomes) == int(g["candidates"]) for g in review)
    print("All candidate intervals by reviewed outcome:",
          {k: sum(int(g[k]) for g in review) for k in outcomes})



if __name__ == "__main__":
    marker_errors()
    physical_counts()
