# Bilateral spreading and trajectory reconstruction in the archived experiments

From the repository root run `python3 report/evidence/reproduce.py`. The script joins the two run-level review files, checks their totals against the review-pass summary, and reproduces the paired marker errors using the Python standard library. The [cube-stacking archive](https://github.com/physical-ai-robot-learning/egocentric-cube-stacking/blob/main/report/evidence/README.md) documents the separate joint-angle analysis.

## Contact and action predictions

The [contact intervention and command evaluation](contact/README.md) use recorded human demonstrations. Run `python3 report/evidence/contact/audit.py` to check the separate 222-candidate screen and recompute the hand-balanced rates. The 215 hardware runs below have a different endpoint.

## Physical runs

The census includes a unique DiT run only when the archive contains a recording, summary and accepted command transmission. The 215 recordings contain 21,183 stored fixed-camera frames. The MP4 streams declare 10 fps, but images were not captured at a uniform 10 Hz. The timing analysis uses the saved camera and joint timestamps. The local robot records and archive copies were deduplicated before counting; the November 30 human-trajectory replays are outside this population.

Each run was screened using the physical distance between grippers recovered from the measured joints. The kinematic screen allows a favorable earlier separation and therefore identifies a possible spread without identifying an acquisition. A positive visual interval requires an initially free garment, subsequent acquisition at both jaws, cloth following the two jaws and a rise in measured separation of at least 100 mm maintained for one second relative to a frame at which both contacts are visible. Native joint samples check spread duration; the interval between successive camera exposures limits what can be inferred about cloth retention between images. Grasp alone, post-release flatness, and completed folds are different endpoints.

| Date | Archived runs | Kinematic candidates | No qualifying measured spread | Single saved frame |
|---|---:|---:|---:|---:|
| Nov 29 | 3 | 0 | 0 | 3 |
| Nov 30 | 36 | 18 | 16 | 2 |
| Dec 2 | 34 | 13 | 19 | 2 |
| Dec 3 | 57 | 39 | 18 | 0 |
| Dec 4 | 85 | 55 | 29 | 1 |
| **Total** | **215** | **125** | **82** | **8** |

In the published recording (R211), the first frames of the full recording show a free shirt. The left and then the right gripper acquired fabric. Source frame 35 gives a conservative reference separation of 268.7 mm. During source frames 49–58, 88 joint samples confirmed a minimum gain of 108.68 mm for 4.665 s. The largest gaps between joint measurements and between saved images in that hold were 127.82 ms and 0.667 s, respectively. No operator contact was seen in the judged interval. The [released MP4](../../media/bimanual_spread_20261204_175332.mp4) shows the retained spread; it starts after acquisition.


### What the images support

All 125 kinematic candidates had selected intervals compared across the fixed camera and the two wrist cameras. The first 12 were selected for close review. The second pass covered the other 113, including 2,309 of their 14,446 recorded frame times and every available frame in 18 runs. The screen checks eligibility throughout the synchronized joint trace, whereas the visual decisions below concern the inspected attempts.

| Review group | Candidate runs | Confirmed bilateral acquisition and retained spread | Cloth followed both jaws, acquisition or regrasp uncertain | Inspected attempt missed the endpoint | Other indeterminate |
|---|---:|---:|---:|---:|---:|
| Initial | 12 | 7 | 3 | 2 | 0 |
| Remaining candidates | 113 | 2 | 0 | 95 | 16 |
| **Total** | **125** | **9** | **3** | **97** | **16** |

Nine distinct recordings contain a verified event: one on Dec 3 and eight on Dec 4. Moved cloth at only one jaw, loss during separation, a partially hidden acquisition and a later retry can each change the interpretation of a clip. An inspected attempt that missed the criterion cannot classify all other moments in that recording. The 82 below-threshold recordings may contain grasps without a qualifying spread. The recordings cover multiple checkpoints and variable layouts; dividing the nine confirmed records by 215 would not estimate a policy success probability.

[Inventory and first-pass observations (215 rows)](physical_runs.csv) · [Second-pass reviews with frame indices (113 rows)](physical_second_pass.csv) · [Counts by review pass](physical_review_counts.csv)

The inventory uses pseudonymous run IDs. `spread_screen` is the measured kinematic classification. `review_scope`, `visual_result` and `native_hold_status` describe the **first pass**; seven initial confirmations were rechecked at native joint sample times. `largest_camera_hold_gap_s` measures the largest gap between saved images in the hold. Five of those seven had a gap longer than one second. The joint signal supports the separation trajectory, but release and reacquisition between exposures cannot be ruled out. The second-pass totals in the table cover the remaining 113 candidates.


## Repeated observations at the same policy step

Joining the 215-row inventory to the [113 second-pass decisions](physical_second_pass.csv) gives nine distinct recordings at seven of 24 logged policy steps. Two step labels recur among the confirmed observations. The first two columns of counts below include every recorded run and every kinematic candidate at each step, respectively. The remaining 22 step labels are pooled in the last row. The [reproduction script](reproduce.py) prints all 24 individually, including steps without a confirmed event.

| Logged DiT step | Recorded runs | Kinematic candidates | Runs with confirmed acquisition and spread | Of those, largest gap between fixed-camera frames during hold ≤1 s |
|---|---:|---:|---:|---:|
| 038055 | 16 | 11 | 2 | 2 |
| 027200 | 8 | 8 | 2 | 0 |
| Other 22 steps | 191 | 106 | 5 | 2 |
| **All steps** | **215** | **125** | **9** | **4** |

| Step | Recording | Minimum gain from bilateral contact (mm) | Measured hold (s) | Largest camera gap in hold (s) |
|---|---|---:|---:|---:|
| 038055 | R153 | 122.11 | 8.415 | 0.535 |
| 038055 | R156 | 103.73 | 3.381 | 0.868 |
| 027200 | R182 | 106.62 | 6.373 | 1.603 |
| 027200 | R183 | 120.29 | 3.288 | 2.168 |

All four recordings are from 4 December on the same apparatus. R153 required reacquisition before its qualifying hold. In R156 the right jaw released just after the scored interval. The additional one-second camera-gap check tests sensitivity to sparse imagery. Tightening that limit to one second leaves two separate recordings in the step-038055 group, and four recordings in the whole archive (R103, R153, R156, R211). Even closely spaced images leave contact between exposures unobserved.

The grouping key is the step number saved by the runtime. The released inventory has no weight digest, layout ID, training-layout membership, or matched linear-versus-fusion trial assignment. A later attempt within a run can qualify. Counts measure recurrence in separate recordings under the same step label. They cannot establish first-attempt reliability, held-out placement performance, or a physical benefit from label fusion. [Prospective paired hardware pilot](paired_layouts.md)

## Hidden-marker reconstruction

The same held-out reference positions were used for linear interpolation and fusion. The panel covers two takes, 30 demonstrations and 6,962 eligible hand-frames. The left side contributed 5,791 frames from 30 demonstrations and the right side 1,171 frames from 26. Four right-hand groups had no eligible frame. A frame could contribute once per physical hand. Each of three mask offsets hid every third four-second block. Scoring kept times within the demonstration with at least two tags in the unmasked reference. The eligible population therefore represents artificially withheld observations from otherwise trackable frames.

The reference is a 3-D gripper point derived from the marker rig. For the baseline, the archived masked trajectories used coordinate-wise linear interpolation of visible tag positions (at least one visible tag), with the end value retained outside the knot range. Re-interpolation from the unmasked visible knots matched the stored baseline coordinates. Fusion estimates came from the corresponding masked Cg trajectory and were interpolated to the reference timestamps. Both errors are Euclidean distances in millimeters in the same frame.

| Aggregation across eligible hand-frames | Left linear | Left fusion | Right linear | Right fusion |
|---|---:|---:|---:|---:|
| Frame-count-weighted mean of demonstration medians | 102.49 | 15.89 | 111.67 | 18.86 |
| Median after pooling frames across demonstrations | 97.31 | 15.62 | 106.06 | 18.11 |

For the first row, take the median within each take, demonstration and hand. Weight that median by the group's eligible frame count, sum and divide by the total eligible frames for that hand. The second row was calculated directly from frame errors in the source archive. The public [60-row demonstration table](marker_groups.csv) reproduces the first row. It includes the stored fusion median alongside the one recomputed from the trajectory. For 18 hand–demonstration windows the retained 50 ms grid left the final eligible frame ambiguous; the original saved group count fixed the boundary. The recalculated fusion medians agreed with all available archived values to within 0.000001 mm. The original checks are in `chain_he2.py` (105–108) and `fusion_metrics.py` (61–63, 74–77). Full per-frame coordinates are held in the experiment archive. Fusion had lower median error in 30/30 left and 22/26 right hand-demonstration pairs with reference frames. One sparsely observed right-hand group (T1, demo 1, three frames) worsened from 162.46 to 340.75 mm.

The earlier text quoted approximately 42 mm for interpolation. Recomputing the archived interpolation on the same frames as the 16/19 mm measurements gave the first row above. The rows are repeated, correlated measurements within two takes. These errors quantify geometric agreement with the withheld markers; they do not measure robotic grasp success.

[Project README](../../README.md) · [English paper](../report_en.pdf)
