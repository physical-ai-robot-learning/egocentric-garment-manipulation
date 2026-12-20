"""Summarize released run annotations and paired hidden-marker demo errors."""
import csv
from collections import Counter, defaultdict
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
    print("hand  demos_with_reference  frames  interpolation_mm  fusion_mm  lower  higher  tied  unscored")
    for hand in ("left", "right"):
        usable = [r for r in groups if r["hand"] == hand and int(r["n"]) > 0]
        count = sum(int(r["n"]) for r in usable)
        estimates = []
        for field in ("original_linear_med_mm", "Cg_med_mm"):
            values = [float(r[field]) for r in usable]
            assert all(isfinite(v) and v >= 0 for v in values)
            estimates.append(sum(int(r["n"]) * v for r, v in zip(usable, values)) / count)
        assert all(abs(float(r["Cg_med_mm"]) - float(r["Cg_archived_med_mm"])) < 1e-5 for r in usable)
        # Each demonstration contributes one comparison, independent of frame count.
        change = [float(r["Cg_med_mm"]) - float(r["original_linear_med_mm"]) for r in usable]
        unscored = sum(r["hand"] == hand and int(r["n"]) == 0 for r in groups)
        assert len(usable) + unscored == 30
        print(hand, len(usable), count, *(f"{value:.5f}" for value in estimates),
              sum(d < 0 for d in change), sum(d > 0 for d in change),
              sum(d == 0 for d in change), unscored)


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
    second_rows = read_rows("physical_second_pass.csv")
    second = {r["run"]: r for r in second_rows}
    candidates = [r for r in rows if r["spread_screen"] == "candidate_100mm_1s"]
    pending = {r["run"] for r in candidates if r["review_scope"] == "sampled_global_overview"}
    assert len(second_rows) == len(second) and pending == second.keys()

    first_labels = {
        "both_acquired_and_held_in_observed_images": "confirmed_endpoint",
        "bimanual_cloth_follow_visible": "bilateral_follow_acquisition_or_regrasp_uncertain",
        "reviewed_windows": "inspected_attempt_did_not_meet",
    }
    second_labels = {
        "confirmed_acquire_and_spread": "confirmed_endpoint",
        "checked_attempt_did_not_meet": "inspected_attempt_did_not_meet",
        "indeterminate": "other_indeterminate",
    }
    by_pass = defaultdict(Counter)
    by_step = defaultdict(Counter)
    events = defaultdict(list)
    for r in rows:
        step = r["policy_step"]
        group = by_step[step]
        group["recorded"] += 1
        if r["spread_screen"] != "candidate_100mm_1s":
            continue
        group["eligible"] += 1
        if r["run"] in second:
            detail = second[r["run"]]
            assert (r["date"], step, r["video_frames"]) == (
                detail["date"], detail["policy_step"], detail["saved_timepoints"])
            outcome = second_labels[detail["visual_result"]]
            review_pass = "Remaining"
            hold, gain, gap = (detail[k] for k in ("hold_s", "min_gain_mm", "cam_max_gap_s"))
        else:
            outcome = first_labels[r["visual_result"]]
            review_pass = "Initial"
            hold, gain, gap = (r[k] for k in ("native_hold_s", "native_hold_min_gain_mm",
                                             "largest_camera_hold_gap_s"))
        by_pass[review_pass][outcome] += 1
        if outcome == "confirmed_endpoint":
            assert float(hold) >= 1 and float(gain) >= 100 and 0 < float(gap) <= float(hold)
            group["confirmed"] += 1
            group["gap_le_1s"] += int(float(gap) <= 1)
            events[step].append((r["run"], hold, gain, gap))

    for summary in review:
        counts = by_pass[summary["review_pass"]]
        assert sum(counts.values()) == int(summary["candidates"])
        assert all(counts[field] == int(summary[field])
                   for field in set(first_labels.values()) | set(second_labels.values()))
    print("Review outcomes:", dict(sum(by_pass.values(), Counter())))
    print("step  recorded  eligible  documented  max_camera_gap_le_1s")
    for step, group in sorted(by_step.items()):
        print(step, *(group[k] for k in ("recorded", "eligible", "confirmed", "gap_le_1s")))
    print("Confirmed intervals: step  run  hold_s  minimum_gain_mm  max_camera_gap_s")
    for step in sorted(events):
        for event in events[step]:
            print(step, *event)
    print("Distinct step labels:", len(by_step), "with events:", len(events),
          "with repeated events:", sum(len(group) >= 2 for group in events.values()))


if __name__ == "__main__":
    marker_errors()
    physical_counts()
