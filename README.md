# Learning to grasp and spread a T-shirt with two robot arms

I adapted two HandUMI grippers to record human motion and jaw opening, calibrated them to a pair of reBot arms and trained policies to grasp and spread a T-shirt. I used **CoTracker3, RGB-D, AprilTags and wrist IMUs** to recover the motion of each jaw tip when the shirt obscured the wrist cameras.

[**CoTracker3 reconstruction**](#cotracker3) · [Four clips · 55.2 s](media/README.md#cotracker3) · [Early MASt3R-SLAM experiment](#mast3r-slam) · [Technical report (PDF)](report/report_en.pdf) · [한국어 개요](README_ko.md)

## Robot demonstration

[![Two real reBot grippers holding a blue T-shirt as the fabric stretches between them](media/bimanual_spread_20261204_175332.gif)](media/bimanual_spread_20261204_175332.mp4?raw=true)

**Physical robot, 4 December 2026.** Both sides of the shirt move with the grippers as the measured distance between the jaw tips increases from **269 to 435 mm**. The continuous clip plays at 4× capture speed. It ends during the spread. [Download MP4](media/bimanual_spread_20261204_175332.mp4?raw=true) · [Recording and timing](media/README.md#bimanual-spread-on-4-december-2026) · [Verify the change in cloth width](#reproduce-the-filmed-spread)

## Trajectory reconstruction

<a id="what-stages-3-and-replay-look-like"></a>

### CoTracker3

**Phase 2 · Reconstructing both jaw tips in 3D.** I recovered the paths of the two hand-held grippers during a human demonstration. Follow **L** and **R** from the camera image to the same jaw tips in the robot base frame. The lines trace their past positions. The colors show which measurements supported each estimate.

[![The same left and right jaw tips labelled L and R in the camera view and in robot coordinates, with a separate tracking status for each hand](media/cotracker3_jaw_tips.gif)](media/README.md#three-frames-from-one-demonstration)

**Pause on the left hand** · [20 · Tag hidden, points visible](media/README.md#frame-20) · [34 · Point tracks lost](media/README.md#frame-34) · [41 · Both tags visible](media/README.md#frame-41)

[Four clips](media/README.md#cotracker3) · [Download the 55.2 s MP4](media/cotracker3_reconstruction.mp4?raw=true) · [From HandUMI to robot commands](report/report_en.md#from-handumi-demonstration-to-robot-commands)

**How I recovered the trajectory**

1. **Track each gripper.** I followed 40 points per gripper with CoTracker3 in the fixed RGB-D view. Aligned depth converted the image tracks to 3D. I fitted the known gripper geometry to these points.
2. **Bridge occlusions.** Visible AprilTags anchored the pose (green). When a tag disappeared, tracks and depth still located the gripper (blue). I used wrist IMU acceleration only when the point tracks also failed (orange).
3. **Create training targets.** I transformed each jaw-tip pose into the robot base frame before solving inverse kinematics. The plot shows the position component of the recovered 6-DoF pose. [Robot execution](#robot-demonstration) is a separate recording.

**How accurate was the recovered position?** In this [12.4 s example](docs/details.md), the left hand relied on point tracking without a marker in 49% of frames. For an independent check, I masked visible tags in 30 held-out demonstrations and measured 3D position error against the withheld gripper reference.

| Hand | Linear interpolation | Sensor fusion | Lower median error with fusion |
|---|---:|---:|---:|
| Left · 5,791 frames | 102.49 mm | **15.89 mm** | 30 of 30 demos |
| Right · 1,171 frames | 111.67 mm | **18.86 mm** | 22 of 26 demos |

I weighted each demonstration’s median error by its eligible frame count. Four right-hand demonstrations had higher error with fusion. Four others lacked reference frames. The test measures position agreement on masked frames. [Protocol and exceptions](report/evidence/README.md#hidden-marker-reconstruction) · [Reproduce the counts](report/evidence/reproduce.py) · [Training labels](docs/history.md#from-replay-to-policy-training-data-october-2627)

### MASt3R-SLAM

**Phase 1 · Replaying a human trajectory.** I first used AprilTags and depth to locate the jaw tips, then filled short gaps with wrist-camera motion estimates. In this earlier recording, **blue** marks MASt3R-SLAM estimates. The motion estimates became unreliable when the cloth filled the wrist cameras during grasping. That failure motivated the switch to external point tracking.

[![Earlier HandUMI replay experiment showing the fixed camera and both reconstructed jaw-tip paths in one world frame](media/trajectory_reconstruction.gif)](media/trajectory_reconstruction.mp4?raw=true)

At **13 s on the camera clock**, both hands lift the shirt. Green marks tag and depth measurements. Orange marks IMU rotation with interpolation. [Download the 40.5 s MP4](media/trajectory_reconstruction.mp4?raw=true) · [See the robot replay](#robot-replay) · [Return to CoTracker3](#cotracker3)

The wearable mechanism is BrikHMP18’s HandUMI. My modifications and calibration are documented in [Hardware and attribution](#hardware-and-attribution).

## Does sensing contact change what the other hand does?

I tested this by changing only the policy's estimate that the supporting jaw held cloth. In four recorded right-hand holds, I paired the same observations and diffusion noise across five seeds. Raising the estimate from 1% to 99% moved the mean probability of the two-hand phase from 56.1% to 62.4%. **The left jaw's first closure stayed unchanged in all 20 comparisons**, including nine in which it never closed. With the hands reversed, timing changed in three of 20 pairs.

A second test exposed how easily the data could hide this failure. Of 93 usable validation windows, only four began with the right hand holding the shirt. I therefore report the two directions separately and give them equal weight. These are offline command predictions. The [robot demonstration](#robot-demonstration) and the 215-run hardware review below document physical behavior.

**Recovering training data for the rarer direction.** I went back to 49 candidate regrasp windows from an earlier wearable recording session. By checking both arms with inverse kinematics and masking invalid targets, I recovered 17 full sequences and 12 partial ones. The partial sequences contribute 259 of the 803 usable action steps. The effect on physical regrasping is still unmeasured. [Trajectory checks and counts](report/evidence/contact/README.md#4-recovering-examples-for-the-underrepresented-direction)

[Contact experiment and results](report/evidence/contact/README.md) · [Recompute the scores](report/evidence/contact/audit.py) · [English report](report/report_en.md#does-contact-evidence-change-the-next-command)

**20 December follow-up.** The expanded recovery set supplied 55 additional action windows, including the 29 above. At the last checkpoint before retraining, the right-hold condition passed in 0 of 4 windows with the fixed seed and in 2 of 20 predictions across five seeds. These are replayed jaw commands. [Training targets and the matched baseline](report/evidence/contact/README.md#6-equal-count-comparisons-before-retraining)

<a id="research-progression"></a>
## How I tested the contact pipeline

- **Recovering a hidden fingertip.** I tested the reconstructed gripper position on frames with deliberately withheld markers. [CoTracker3 results](#cotracker3) · [Held-out test](docs/results.md) · [Tag-free collection and return to tags](docs/status_2026-11-26.md)
- **Finding a missed grasp on the robot.** I replayed the same plan twice and compared the human reference, commanded joints and measured joints. Replays agreed to about 1 mm, yet the jaws closed on the table after the shirt was moved. I also measured command delays separately on each arm and jaw. [Replay measurements](docs/results.md) · [Timing experiment](docs/status_2026-11-12.md)
- **Testing what each wrist camera contributes.** After observing arm confusion on hardware, I swapped the wrist images on three fixed human inputs. The X-VLA forecast changed by 0–1 mm, versus 18–62 mm when both views were greyed. I then tested a policy with wrist features assigned to each arm. [Wrist experiment](docs/status_2026-11-18.md) · [State and table-height checks](docs/status_2026-11-23.md)
- **Following contact on hardware.** The sequence progressed from one sleeve to a bilateral spread. The December video pairs physical cloth motion with jaw separation. The FoldNet++ evaluations below score predictions on held-out human demonstrations. [Filmed trials](media/README.md) · [December evaluation](docs/status_2026-12-06.md)

## Reproduce the filmed spread

The grippers can separate after a miss. To check the movement of the shirt itself, I measured the central horizontal span of its blue pixels in all 94 frames of the released crop. It grew from **141 to 251 pixels**. Lowering and raising the color threshold gave the same 110-pixel increase. This measures apparent widening during one retained spread. The clip starts after acquisition and ends before release. [Figure and measurement definition](report/report_en.md#measuring-the-shirt-separately-from-the-jaws) · [Python source](report/measure_spread.py)

From a checkout with Python 3 and FFmpeg on the path:

```sh
python3 report/measure_spread.py --csv spread_by_frame.csv
```

Two earlier replays show why the video matters. With the shirt 15–20 cm farther away than in the demonstration, the jaws closed on the table. In a separate replay they caught and dragged an edge. [Miss, run 195745](media/replay2_195745_shirt_far_robot_time_94s_v2.mp4) · [Edge caught, run 200335](media/replay3_200335_shirt_moved_robot_time_94s_v2.mp4)

## What can be judged in the 215 physical runs?

Nine distinct runs show the garment initially free, acquisition at both jaws, and fabric moving with both jaws while their measured separation increased by at least 100 mm for at least one second. The 215-run screen identified 125 kinematic candidates; selected contact windows in all 125 were checked against the global and both wrist views. The 82 runs below the motion criterion could still contain a grasp, and eight had only one saved image. Later attempts in a run and momentary releases between images were not exhaustively observable. The nine are documented occurrences across mixed policies and layouts. [Per-run evidence, criteria and counts](report/evidence/README.md#physical-runs)

**Does the same policy step spread the shirt more than once?** Yes. At DiT step **038055**, R153 and R156 maintained a measured spread of at least 100 mm for **8.415 s and 3.381 s**, respectively. The longest gap between fixed-camera frames during either hold was 0.868 s. A second step, **027200**, had two qualifying recordings with wider camera gaps (1.603 and 2.168 s). All four were recorded on 4 December. The logs identify the step and recording, but do not link each start to a measured layout or training-set membership. [All 24 steps, denominators and camera coverage](report/evidence/README.md#repeated-observations-at-the-same-policy-step) · [Paired test on held-out layouts](report/evidence/paired_layouts.md)

The representative recording is R211. After acquisition, 88 joint samples showed at least 108.68 mm of additional separation for 4.665 s. Camera exposures in this hold were at most 0.667 s apart. [Watch the released spread](media/bimanual_spread_20261204_175332.mp4?raw=true)

### How much visual evidence survives a stricter check?

**20 December 2026.** The longest measured spread lasted 29.879 s, but its largest fixed-camera gap was 2.337 s. I therefore varied the minimum duration and maximum interval between camera frames for the nine previously confirmed spreads. I used the original interval boundaries and the original 100 mm separation criterion.

![Duration of each of nine physical spreads beside the longest gap between fixed-camera frames](report/evidence/retention.svg)

| Minimum duration | No extra gap filter | Gaps ≤1 s | Gaps ≤0.5 s |
|---|---:|---:|---:|
| 1 s | 9 | 4 | 1 |
| 3 s | 8 | 3 | 0 |
| 5 s | 5 | 1 | 0 |

At three seconds with gaps of at most one second, R153 and R156 still share a checkpoint and R211 also qualifies. At five seconds only R153 remains under the same gap limit. These counts measure sensitivity to the evidence requirements. A recording excluded by the gap filter has insufficient visual coverage for that check. It may still contain a physical grasp.

Run `python3 report/evidence/retention.py` for the IDs in each cell. [Calculation](report/evidence/retention.py) · [First review](report/evidence/physical_runs.csv) · [Second review](report/evidence/physical_second_pass.csv)

**Next physical test.** Would another wrist view change which edge the free hand grasps? I propose comparing immediate action, a view selected for information and a view selected for predicted retention. [View selection, matched layouts and scoring](report/evidence/view_choice.md)

## December evaluation

| Evidence | Result |
|---|---|
| Physical DiT deployment | 215 distinct runs from 29 November through 4 December had video, a run summary and transmitted commands. Joint telemetry admitted 125 runs for a 100 mm, one-second spread, ruled out that recorded movement in 82, and eight recordings had one saved frame. [Retrospective review](report/evidence/README.md#physical-runs) |
| DiT trajectory prediction | On 1,882 starting frames from 48 held-out demonstrations, epoch 47 had higher jaw-close F1 (0.490 vs 0.467), while epoch 55 had lower mean fingertip error (43.62 vs 44.26 mm). The clip uses epoch 55. |
| FoldNet++ on human demonstrations | Epoch 11 predicted a sustained 2 cm rise of both closed jaws on 13 of 20 selected positive demonstrations, up from 10 at epoch 10. This measures predicted motion on human data. |

[December results and denominators](docs/status_2026-12-06.md) · [Earlier replay and contact experiments](docs/results.md)

## Reading guide

[Trajectory reconstruction](#trajectory-reconstruction) · [Pipeline](#pipeline) · [Replay and calibration](#results) · [Development record](#development-record) · [Hardware and attribution](#hardware-and-attribution) · [Code availability](#code-availability)

## Pipeline

Everything is expressed in the robot base frame on one host clock: the fixed camera is calibrated to the robot, and
for marker-based collections each take started on measured marks. The tag-free collection used black L tapes and resting IMU heading from 11–25 November; marker anchoring resumed on 26 November. Details and the replay track:
[docs/pipeline.md](docs/pipeline.md).

| stage | what it does |
|---|---|
| 0 · calibrate | camera ↔ robot (re-solved after every camera move) and marker rig → jaw tip |
| 1 · record | fixed RGB-D camera, two wrist cameras, wrist IMUs and jaw servos on one host clock |
| 2 · pose seed + jaw state | marker pose of each gripper; jaw opening from the servo used as an encoder |
| 3 · point tracking + fusion | CoTracker3 points on the fixed camera, anchored by markers (or by the start pose and IMU heading without markers), IMU only inside gaps |
| 4 · trims + quality grade | idle start / end trimmed; GOLD / SILVER / REJECT per demonstration from tracking gaps |
| 5 · labels + dataset | Cartesian jaw-tip labels before inverse kinematics, IK feasibility diagnostics, LeRobot dataset, 0.3× time-stretch |
| 5b · grasp labels | wrist-camera held / empty labels → causal grasp probability (p_grasp) per frame |
| 6 · train | DiT (UMI cloth recipe) and X-VLA fine-tunes with loss masks over tracking gaps |
| 7 · deploy + evaluate | receding-horizon execution on the robot (DRY run first, latency matching), offline evaluation on held-out demonstrations |
| replay track (10-08 → 10-22) | robotized human trajectory replayed open loop, compared with the human on one clock |

### Robot replay

**Robot replay of a human demonstration.** The converted two-arm trajectory of a human demonstration (left) executed on
the reBot arms (right), run 200335, same fixed camera, one clock, shown at robot speed (0.35×). The robot follows the
demonstrated motion and its jaws catch the shirt edge and drag it; folding itself was not achieved by replay
(details: [docs/history.md](docs/history.md#overview-as-of-2-november)).

![Human demonstration vs. robot replay, robot speed](media/replay3_200335_robot_time_94s_large.gif)

![human vs robot replay](media/human_vs_robot_replay_large.gif)

*Human demonstration (left) vs. robot replay of the converted trajectory (right). Same fixed camera, aligned on one
clock, shown at the human's speed; the bar shows the robot jaw commands.*

## Results

Measured in October and November 2026 on one setup with one demonstrator. Full tables and metric definitions:
[docs/results.md](docs/results.md) and the [technical report](https://github.com/physical-ai-robot-learning/egocentric-garment-manipulation/blob/0c5c1cf332a24e3f55087c6b646f0dd979b37018/report/report_en.pdf) (to 28 November); the 11-05 and
11-07 numbers: status notes [11-05](docs/status_2026-11-05.md), [11-07](docs/status_2026-11-07.md); after the report:
[11-12](docs/status_2026-11-12.md), [11-16](docs/status_2026-11-16.md), [11-18](docs/status_2026-11-18.md), [11-23](docs/status_2026-11-23.md), [11-26](docs/status_2026-11-26.md), [11-27](docs/status_2026-11-27.md), [11-28](docs/status_2026-11-28.md).

| milestone | result |
|---|---|
| Calibration | camera ↔ robot: 0.98 px held-out reprojection (≈1.3 mm lateral); UMI marker rig → jaw tip: 1–4 mm static (leave-one-out 1.8–4.8 mm) |
| Single-arm replay parity | 16/18 translation strokes pass; median per-axis RMSE 5.5–11.6 mm; rotation strokes pass, 0.3–1.6° median error; command vs. human ≤ 3.4 mm, so the residual was robot tracking |
| First cloth grasp from human data | the right arm replayed a grasp window of a demonstration and picked up and lifted the T-shirt |
| Full two-arm replay of one 33 s demo (94 s at 0.35× speed) | four runs with one unchanged plan repeat within ≈1 mm; robot within 2–8 mm (xy) of its command at grasps |
| Error vs. the human | whole-demo position RMSE ≈17 mm (right) / ≈30 mm (left) against the replayed (robotized) human path; ≈22 / 32–34 mm against the raw human path |
| Jaw height at grasp | after allowing finger contact, jaws close 14–16 mm (right) / 5–19 mm (left) above the table (human ≈10 mm), within 2–8 mm of the commanded position |
| Folding like the human | **not achieved / not yet.** In the best run the jaws caught the shirt edge and dragged it; no success rate is reported |
| Wrist-camera SLAM as pose source | **rejected.** MASt3R-SLAM kept 19–48 % of frames (0–38 % around grasps); ORB-SLAM3 mono-inertial scale diverged |
| Point tracking (CoTracker) + markers + IMU (10-24/25) | matched withheld frames, linear interpolation → fusion (mm): left 102.49 → 15.89, right 111.67 → 18.86; [frame-weighted demonstration medians](report/evidence/README.md#hidden-marker-reconstruction) |
| Flattening dataset (10-26/27) | 300 successful demos of 318; of the first 139 graded, 133 GOLD / 5 SILVER / 1 REJECT |
| Labels before vs after IK (10-26) | first 139 demos (≈123k arm-frames): IK → FK moves the target by p95 ≈ 58 mm at grasps (53 mm overall); 20.3 % of frames need a large IK correction, 0.8 % are out of reach |
| Label table clearance (10-29) | lifted 44 % of label frames, median 27 mm (max 65) — removed; label F = fused human jaw tip (gripper axes, 0.25 s smoothing), no lift or clamp |
| Demonstration speed (10-29) | human jaw tip p95 0.93 m/s, 127 °/s — too fast for the arms → 0.3× time-stretched data set |
| Wrist-camera placement (10-29) | robot wrist cameras tilt 11–13° less toward the tool axis and sit 25–44 mm closer than the UMI ones (table-tag PnP) |
| Policy, as of 10-27 | not yet trained on our data; a pretrained-only diffusion policy (Soft-Fold-pretrained DiT) ran on the robot in dry runs without safety violations |
| Policies on the robot (10-28 →) | DiT and X-VLA fine-tuned on the 281 GOLD demos, observed in robot trials that were not counted: approach the cloth, stop short, close the jaws early — **no success rate** |
| Pinching one sleeve, left hand (11-02) | DiT fine-tuned on 197 pinching demos (50-epoch checkpoint): successful grasps observed in real-robot trials on 2 November; trials were not counted — **no success rate**. After a miss it grabs elsewhere instead of retrying |
| Flattening, FLAT250 (11-04/05) | val / test `val_score_mm` 71.67 / 72.27 (initial) → **52.56 / 52.32** (epoch 13, best); no counted robot result |
| Grasp held / empty (11-05) | wrist-camera classifier, take-grouped 5-fold CV per event: F1 held 0.90, empty 0.78 |
| Flattening, FLAT-PGRASP 0.3× (11-05 → 11-07) | train 301 / val 46 / test 45 demos; val / test `val_score_mm` 75.88 / 76.08 (epoch 1) → **46.04 / 46.61** (epoch 53, best); not comparable with FLAT250 (different held-out sets) |
| Deploy latency (11-06) | measured command-to-motion delay: arm 58 / 64 ms, jaw 173 / 171 ms (left / right); cameras: fixed 1.4 ms, wrist 38 / 61 ms — matched in the deploy |
| X-VLA on the flattening data (11-10 →) | from our SoftFold checkpoint (650k), domain 22, 416 training demos: jaw-tip error 16 rows ahead 36.7 / 36.3 mm (val / test) vs DiT 38.5 / 36.8 mm and hold 54.6 / 54.9 mm on the same anchors (11-16); on the robot (11-16, uncounted) wrong-arm motions: left / right wrist swap changes its output by 0–1 mm |
| Wrist-primary flow policy (11-17 →) | 0.5× set, 537 train demos (177 with recovery), val 42 / test 43: 32-row jaw-tip error 52.4 / 52.0 mm vs hold 83.1 / 81.7 mm; on the robot (11-18, uncounted) grasps the cloth, drift traced to wrist-camera lighting, right jaw rarely opens — **no success rate**; stopped at epoch 67: 48.7 / 47.9 mm (11-19) |
| DiT, 34-D state + spatial attention (11-19 →) | 0.7× set; state adds jaw-tip height above the table and jaw opening; 574 val anchors, moving segments: 75.8 mm (5 steps) vs X-VLA with per-wrist embeddings 81.0, X-VLA from the public folding checkpoint 86.5, hold 123.6 mm; robot deploy tests 11-23, uncounted |
| Where the DiT grasps (11-23) | 247 val grasps: from 0.5 s before, closes in 93.7 %, median 17.8 mm from the human's grasp point; from 1.5 s before, 20.2 % of plans within 20 mm. Operator marks lie a median 34 px from the demos' grasp points; wrist-feature AUC for a marked seam point 0.585 (0.82 from a native-resolution crop) |
| X-VLA on the robot (11-23) | deploy output equals offline output; arms did not approach the shirt; greying the robot arms in the fixed camera made the left arm rise ~18 cm; no longer pursued for this task |
| High-res wrist DiT (11-23/24) | 448×252 wrist view + native 224 crop, CLIP layers 4/8/12, four-target goal head; val (36 anchors × 2 seeds) lowest 47.6–48.5 mm at epochs 5/7/16/24, ~7 mm on train; native vs blurred wrist input 56.36 vs 56.39 mm; seam blur moves the path by a median 0.54 mm |
| Grasp moments (11-24/25) | jaw closings caught within ±200 ms: train 93 / 90 %, val 48 / 54 %; grasp-moment sampling 47–48 / 52–53 % (no change) |
| Scripted grasp test (11-25) | point clicked by a person, robot descends and closes: 4 of 9 recorded trials held 3 s (right 3/4, left 1/5), 2 runs unrecorded; tests the robot, not a policy |
| Data restart (11-25/26) | 25 Nov: 1 GOLD / 27 SILVER / 72 REJECT of 100 (units too close to the depth camera); 26 Nov: fixed camera 29.9 Hz, wrist 1920×1080, one AprilTag per unit (28 → 11 / 40 → 13 mm); earlier demos no longer used for training |
| New training set (11-26/27) | 236 demos of 26–27 Nov after video review (final, 11-28); tag-first factor graph (hidden-tag p90 47.5 → 42.1 mm left, 58.2 → 48.7 mm right, same demos); right jaw of 106 demos recovered from wrist video (MAE 0.017, F1 1.00); binary jaw at 0.3; no test on a separate take; 100-epoch fine-tune running, no validation result yet (11-28) |
| Robot table (11-19) | robot table 24.8 / 22.2 mm (left / right) above the data's table; left shoulder offset corrected (table spread 10.5 → 3.8 mm) |
| Tag-free pose (11-11/12) | tagged take processed without tags vs its tag measurements: jaw-tip error left 17 mm, right 9–14 mm; 11-12 camera re-aim corrected by depth-scene ICP (`robot_cam_v007`; uncorrected 6–27 mm) |
| Flattening on the robot (11-06/07) | 0.3× looked better than 1.0× on the robot (6 November); on 7 November both jaws took the shirt edges and spread it, then it bunched up again; the shirt was not laid flat. 27 runs, not counted or scored — **no success rate** |

![Pinching on the real robot, 2 November](media/pinching_robot_20261102_113704.gif)

*Real-robot pinching run of 2 November 2026, 11:37 (one of two runs the operator judged successful; trials were not
counted). Top: fixed camera with the policy's next jaw targets; bottom: the two wrist-camera inputs. About 2.8× real
time. More: [history](docs/history.md#pinching-10-30--11-02-first-real-robot-grasps-trials-not-counted).*

**Limitations.** No success rate: replays were judged by measurement and video, and the policy runs, including the
pinching grasps of 2 November, are observations from uncounted trials. One demonstration was replayed in full on both
arms; the ≈1 mm repeatability shows determinism, not generality. Replay is open loop (the cloth must start where the
human's did). Relative parity metrics hide constant offsets; absolute placement was checked by tape and video. Full
list: [history](docs/history.md#limitations).

## Development record

The full experiment history retains the changes in data collection, unsuccessful hardware transfers, camera re-aims and per-checkpoint observations.

- <a id="what-changed-and-why-short-decision-log"></a>[What changed and why (short decision log)](docs/development-record.md#what-changed-and-why-short-decision-log)
- <a id="experiments-through-28-november"></a>[Experiments through 28 November](docs/development-record.md#experiments-through-28-november)
- <a id="latest-robot-run-interim-report-7-november"></a>[Latest robot run (interim report, 7 November)](docs/development-record.md#latest-robot-run-interim-report-7-november)
- <a id="tag-free-conversion-12-november"></a>[Tag-free conversion (12 November)](docs/development-record.md#tag-free-conversion-12-november)
- <a id="earlier-evaluation-on-6-december"></a>[Earlier evaluation on 6 December](docs/development-record.md#earlier-evaluation-on-6-december)

## Hardware and attribution

> **HandUMI is not our design.** It was designed and published by **BrikHMP18** (murobotics-ai, Apache-2.0):
> [murobotics-ai/handumi-hw](https://github.com/murobotics-ai/handumi-hw). [`hardware/umihand/`](hardware/umihand/README.md)
> is our build copy of the upstream files plus our changes.

![UMI hands](media/umi_hands.jpg)

*The two hand-worn grippers (left / right), each with three fiducial markers (photo from 10-21, before 23 October;
since then a fourth, smaller 30 mm marker sits on the back of each wrist camera).*

We printed and assembled the upstream parts and made small changes for our use: a wrist IMU instead of VR tracking,
several AprilTags per hand on different faces (so at least one tends to face the external camera; a fourth, smaller one
on the back of the wrist camera since 23 October, whose single-tag planar pose flip is resolved with the IMU), modified
controller-support connector, camera mount and servo cover (`hardware/umihand/mods/`), and, between 13 and 28 October,
removal of the jaw servo (jaw state was inferred from the wrist video). On 29 October the servo was put back as a
torque-off encoder that records the jaw opening (Feetech STS3215; [pipeline](docs/pipeline.md#pose-reconstruction-and-validation-stages-24), step 5).
HandUMI itself follows the Universal Manipulation Interface (UMI, Chi et al., RSS 2024). See [ATTRIBUTION.md](ATTRIBUTION.md).

The robot is the reBot B601-DM (two 6-DoF arms with parallel jaws, driven by our MIT-mode bridge); its vendor LeRobot
plugin and URDF are not included. The fixed camera is an Orbbec Gemini 336 RGB-D above the table (113 cm). Full unit
list: [pipeline](docs/pipeline.md#system-at-a-glance). Previous work:
[egocentric-cube-stacking](https://github.com/physical-ai-robot-learning/egocentric-cube-stacking); related work:
[history](docs/history.md#previous-and-related-work).

## What is in this repository

This release includes the [video measurement script](report/measure_spread.py), experiment records, technical report and media. [Implementation access](#code-availability)

| path | what |
|---|---|
| `README.md`, `README_ko.md` | status, pipeline, results, decision log, hardware and attribution |
| [`report/`](report/README.md) | English research manuscript and archived editions |
| [`docs/`](docs/) | [pipeline](docs/pipeline.md), [history](docs/history.md), [details](docs/details.md), [results](docs/results.md), [provenance](docs/provenance.md), status notes [11-05](docs/status_2026-11-05.md) / [11-07](docs/status_2026-11-07.md) / [11-12](docs/status_2026-11-12.md) / [11-16](docs/status_2026-11-16.md) / [11-18](docs/status_2026-11-18.md) / [11-23](docs/status_2026-11-23.md), [11-26](docs/status_2026-11-26.md), [11-27](docs/status_2026-11-27.md), [11-28](docs/status_2026-11-28.md) |
| [`media/`](media/README.md) | GIFs, videos and photos of the real setup, the converted data and the robot |
| [`hardware/umihand/`](hardware/umihand/README.md) | HandUMI build copy (BrikHMP18's design, Apache-2.0) and our modified parts |

## Code availability

The [video measurement script](report/measure_spread.py) is public. The full recorder, reconstruction, training and robot deployment implementation is private. Research access may be considered upon reasonable request (please open an issue in this repository). The code comprises the recorder and
calibration, the pose pipeline (fixed-camera point tracking, markers, IMU; tag-free mode), servo-encoder jaw labels, the
grasp-probability labeller, the label and dataset builders, DiT and X-VLA training, the receding-horizon robot deploy,
characterization tests, and the script that checked every number in the November technical report against the record it comes
from (336 claims, 0 failed on 28 November). Code paths named in this README and in the documents refer to that code.

The real-system numbers come from recorded data that is not published (raw takes, datasets, trained checkpoints); the
reBot vendor plugin and URDF and the robot-PC driver stack are third-party and not included in either version.

## License, acknowledgements, citation

**License.** This is a research project in progress, not a product. Numbers are from one setup, one demonstrator and a
small number of runs, and are reported as measured, including failures. The documentation, report and media in this
repository are licensed under the **PolyForm Noncommercial License 1.0.0** ([LICENSE](LICENSE)): free for
research, teaching, personal and other noncommercial use; **commercial use is not permitted** without a separate
written agreement with the author. Exception: `hardware/umihand/` keeps the upstream HandUMI Apache-2.0 licence
([LICENSE](hardware/umihand/LICENSE), [NOTICE](hardware/umihand/NOTICE.md)). Third-party designs and methods remain
under their own licences ([ATTRIBUTION.md](ATTRIBUTION.md)).

**Acknowledgements.** The hand-worn gripper is HandUMI by BrikHMP18 ([murobotics-ai/handumi-hw](https://github.com/murobotics-ai/handumi-hw), Apache-2.0),
following UMI (Chi et al., RSS 2024); see [Hardware and attribution](#hardware-and-attribution) and [ATTRIBUTION.md](ATTRIBUTION.md).
Pretraining data named in the training plan: Soft-Fold, iPhUMI (MIT), PrimeBot UMI (CC BY-SA 4.0).

**Provenance.** Until 1 November 2026 the full code and detailed notes lived in a separate working repository,
`egocentric-laundry-folding`, and this repository held the public write-up; the two were merged here. On 5 November
the code was restructured into its current layout. On 16 November this public version was reduced to documentation,
the technical report and media; the code is not publicly released. The archived technical reports in `report/archive/`
and the dated status notes name the code paths of their date.

**Citation.** See [CITATION.cff](CITATION.cff) (GitHub's "Cite this repository").

```bibtex
@misc{lee_egocentric_garment_manipulation,
  author       = {Lee, Jeong Hwan},
  title        = {Egocentric Human Demonstrations for Bimanual Garment Manipulation},
  howpublished = {\url{https://github.com/physical-ai-robot-learning/egocentric-garment-manipulation}}
}
```

**Author.** **Jeong Hwan Lee** — Robotics Engineer, Physical AI / Robot Learning

Interests: learning robot manipulation from human demonstrations; egocentric and wearable data capture;
cross-embodiment action representations; bimanual and deformable-object manipulation; vision-language-action models;
calibration and evaluation methodology for robot-learning data.

GitHub: <https://github.com/physical-ai-robot-learning>
