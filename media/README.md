# Media

## Trajectory reconstruction

### CoTracker3

**Phase 2 · Policy training.** [Download the four chapters as one MP4 · 55.2 s](cotracker3_reconstruction.mp4?raw=true) · [Method and held-out results](../README.md#cotracker3) · [Early replay experiment](#mast3r-slam)

These are human demonstrations recorded with HandUMI. Times below refer to the edited video. The clocks inside the recordings follow the original demonstrations. The last two chapters show the same motion from different views.

#### 1. Both hands in 3D

**00:00.0–00:12.4 · 26 October.** Match L and R across the camera view and the 3D plot. Both panels show the same human demonstration. The plot uses robot coordinates. [Three frames in detail](#three-frames-from-one-demonstration) · [Original camera clock and full axes](flatten_gold_trajectory_sources.gif) · [Source breakdown](../docs/details.md)

[![HandUMI demonstration with matched left and right jaw-tip labels and per-hand measurement sources](cotracker3_jaw_tips.gif)](#three-frames-from-one-demonstration)

#### 2. Three sleeve pinches

**00:12.4–00:35.2 · 1 November.** Each reset begins a new left-hand demonstration. The right gripper stays at its starting position. The [technical report](../report/report_en.md#recovering-contact-centered-action-labels) shows a frame from the first pinch. [Download these three demonstrations · 22.8 s](pinching_cg_gold_trajectory_sources.mp4?raw=true)

![Left gripper pinching a sleeve in three separate trials, with the 3D path alongside](pinching_cg_gold_trajectory_sources.gif)

#### 3. Withholding a visible marker

**00:35.2–00:45.2 · 4 November.** Yellow points show CoTracker3 tracks. Compare the orange ring, estimated with the tag withheld, with the white cross at the tag reference. The filled dot shows the fused jaw tip.

![Point tracks, fused jaw tips and withheld-tag estimates over a blue shirt](flatten_1104_125556_d01_gold_tracking.gif)

#### 4. Checking the same movement across cameras

**00:45.2–00:55.2 · 4 November.** The wrist cameras show when cloth obscures the view. The plots show the three position coordinates and the hidden-marker error over time for each hand. This training example illustrates the check. The [numerical evaluation](../report/evidence/README.md#hidden-marker-reconstruction) uses a separate set of 30 held-out demonstrations.

![Fixed view, two wrist cameras and time series of left and right gripper position and reconstruction error](flatten_1104_125556_d01_gold_conversion_qa.gif)

### Three frames from one demonstration

These stills come from the 62-frame [CoTracker3 animation](#cotracker3). The letters identify the existing jaw-tip markers in the two panels. The status beneath each hand follows the color at its current tip. The 3D plot changes viewing angle during playback. Read positions against its axes, in millimetres.

#### Frame 20

**Left tag hidden, right tag visible.** The left jaw is raised. I used point tracks and aligned depth to recover its location while the AprilTag was hidden. The right jaw remains near its starting position.

![Frame 20 with a blue left-hand estimate and a green right-hand anchor](jaw_frame_20.png)

#### Frame 34

**Point tracking briefly drops out on the left.** The orange segment shows where wrist IMU acceleration contributes to the estimate. The right tag is still visible. This frame illustrates why marker loss and point-track loss require different handling.

![Frame 34 with an orange segment at the left jaw and a visible marker at the right jaw](jaw_frame_34.png)

#### Frame 41

**Both tags visible.** The two hands have moved apart. Both current markers are green. The blue and orange segments record earlier parts of the path.

![Frame 41 with both grippers spread apart and their positions anchored by AprilTags](jaw_frame_41.png)

The annotations follow the points in the [original render](flatten_gold_trajectory_sources.gif). These are presentation frames from the same take. The [held-out error analysis](../report/evidence/README.md#hidden-marker-reconstruction) uses independent recordings.

[Return to the reconstruction](../README.md#cotracker3) · [View robot execution](../README.md#robot-demonstration)

### MASt3R-SLAM

**Phase 1 · Open-loop replay.** [Watch the earlier reconstruction](../README.md#mast3r-slam) · [Download the 40.5 s MP4](trajectory_reconstruction.mp4?raw=true)

In this recording, blue indicates wrist-camera SLAM estimates. AprilTags and depth provide the green anchors. Orange marks IMU rotation with interpolation. The [inline preview](trajectory_reconstruction.gif) and MP4 preserve the [original visualization](trajectory_reconstruction_large.gif?raw=true) at 4 fps for 162 frames. The clock in the image reaches 36.0 s.

## Bimanual spread on 4 December 2026

[Download the cropped, silent MP4](bimanual_spread_20261204_175332.mp4?raw=true) · [Animated preview](bimanual_spread_20261204_175332.gif)

Run `dit_go_20261204_175332` used DiT checkpoint `048675` (epoch 55). It was selected from 85 recorded physical runs that day for continuous visible contact on both sides of the shirt as the arms moved apart. The measured tool-center-point separation increased from 269 to 435 mm. The clip begins with fabric already in both jaws and ends during the spread.

Frames 33 through 58 correspond to 3.30–5.90 s of the original UI recording and about 19.73–34.53 s on the deployment log clock. The export uses camera exposure times to play at 4× real time (3.92 s, 24 fps). Only the fixed-camera work surface is shown. This selected interval has no scored release, final flatness or fold.

## File index

Clips and photos of the real setup, cut from the project's own recordings by the author. Take / run numbers in the
file names are recording timestamps (HHMMSS). "human time" = shown at the demonstrator's speed (33 s demo), "robot time" =
shown at the replay speed (94 s at 0.35×).

| file | what | used in |
|---|---|---|
| `human_vs_robot_replay_large.gif` | human demonstration vs. robot replay of the converted trajectory, same fixed camera, human speed; the bar shows the robot jaw commands | [README](../README.md) (top), [README_ko](../README_ko.md) |
| `replay3_200335_robot_time_94s_large.gif` | human demo (left) vs. two-arm replay (right), run 200335, same fixed camera, one clock, robot speed; the jaws catch the shirt edge and drag it | [README](../README.md#robot-replay), [docs/history.md](../docs/history.md#overview-as-of-2-november) |
| `flatten_policy_rollout_20261107_165051.gif` | interim report: learned flattening DiT (0.3× data, p_grasp, epoch 77) on the robot, run 165051, 7 November, fixed camera, first 97 s at about 6×; both jaws take an edge and spread the shirt; picked from 27 uncounted runs | [README](../README.md#latest-robot-run-interim-report-7-november), [README_ko](../README_ko.md), [status note](../docs/status_2026-11-07.md) |
| `tagfree_20261112_135910_d02.{gif,mp4}` | tag-free conversion of a flattening demo (no AprilTags; take 20261112_135910 demo 2, GOLD, train): jaw-tip poses + paths on the fixed camera, wrist cameras beside, about 2× | [README](../README.md#tag-free-conversion-12-november), [README_ko](../README_ko.md), [status note](../docs/status_2026-11-12.md) |
| `replay2_195745_human_time_33s_large.gif` | replay run 195745 (take 171057 demo 2), human vs. robot, human speed; the shirt lay 15–20 cm farther away, so the jaws closed on the empty table | [docs/details.md §5](../docs/details.md) |
| `replay1_195154_shirt_far_partial_human_time_33s_v2.{gif,mp4}` | replay run 195154, shirt farther than in the demo, partial run, human speed | – |
| `replay2_195745_shirt_far_human_time_33s_v2.{mp4}`, `replay2_195745_shirt_far_robot_time_94s_v2.{gif,mp4}` | replay run 195745, shirt farther than in the demo, at human and at robot speed | – |
| `replay3_200335_shirt_moved_human_time_33s_v2.{gif,mp4}`, `replay3_200335_shirt_moved_robot_time_94s_v2.mp4` | replay run 200335, shirt moved, at human and at robot speed | – |
| [`cotracker3_reconstruction.mp4`](cotracker3_reconstruction.mp4?raw=true) | Four annotated chapters from the recordings above, retaining their playback speed. | [CoTracker3](#cotracker3), [README](../README.md#cotracker3) |
| [`trajectory_reconstruction.mp4`](trajectory_reconstruction.mp4?raw=true) / [`trajectory_reconstruction_large.gif`](trajectory_reconstruction_large.gif?raw=true) | jaw-tip paths in the fixed camera and a shared 3D frame during one two-handed demonstration | [README](../README.md#mast3r-slam), [pipeline](../docs/pipeline.md#pose-reconstruction-and-validation-stages-24), [details](../docs/details.md) |
| `flatten_gold_trajectory_sources.gif` | one GOLD flattening demonstration (Oct 26), jaw-tip paths coloured by pose source (marker / point tracking / IMU) | [README](../README.md#cotracker3), [docs/history.md](../docs/history.md#from-replay-to-policy-training-data-october-2627), [docs/details.md](../docs/details.md) |
| `flatten_fusion_qa_gold.gif` | per-demo fusion QA video of a GOLD demo: fused jaw tips, hidden-marker estimate, marker, raw CoTracker points | [docs/details.md](../docs/details.md) |
| `flatten_fusion_qa_silver_redborder.gif` | QA video of a SILVER demo; the frame turns red while the hidden-marker estimate is more than 10 cm off | [docs/details.md](../docs/details.md) |
| `public_data_softfold_iphumi_primeumi.gif` | one episode each of the pretraining sources: Soft-Fold, iPhUMI, PrimeBot UMI | [docs/details.md](../docs/details.md) |
| `deploy_dit_dryrun_ui.gif` | dry run of a DiT checkpoint in the deploy UI (no command sent): predicted 32-step jaw-tip paths, top view, wrist cameras, live checks | [docs/details.md](../docs/details.md) |
| `pipeline.png` | pipeline overview figure (record → pose → … ) | [docs/details.md](../docs/details.md) |
| `umi_hands.jpg` | the two hand-worn grippers (HandUMI build) with their fiducial markers, photo from 10-21 | [README](../README.md#hardware-and-attribution) |
| `umi_wrist_fisheye_right.jpg` | a frame from the right UMI wrist fisheye camera: the jaws, the cloth and a table tag in view | – |
| `start_markers.jpg` | (a) the two start markers (IDs 400 / 401) with their measured robot coordinates, (b) a take starting with the grippers there | [docs/pipeline.md](../docs/pipeline.md#stage-0--one-world-frame-for-human-and-robot) |
| `world_frame_start_markers.jpg` | the same two panels without the IDs and coordinates | (copy in `report/figures/`) |
| `orbbec_global_view_demo2_start.jpg` | the fixed Orbbec camera's view at the start of a demo: both grippers on the start markers, shirt laid out, both arms in view | – |
| `pinching_cg_gold_trajectory_sources.gif` / `.mp4` | three GOLD left-hand pinching demonstrations (11-01), Cg-fused jaw-tip paths coloured by pose source; rendered with `laundry_tracking.fusion.render_sources` (was `garment_pipeline.fusion_stack.orbbec.v2b.fusion.render_traj_sources`) | [docs/history.md](../docs/history.md#pinching-10-30--11-02-first-real-robot-grasps-trials-not-counted) |
| `pinching_robot_20261102_113704.gif` | real-robot pinching run of 2 November, 11:37 (50-epoch checkpoint of the 197-demo DiT fine-tune; one of two runs the operator judged successful; trials not counted): fixed-camera view + both wrist-camera inputs cropped from the deploy UI, one frame per 1.4 s plan cycle, about 2.8× real time | [README](../README.md#results), [docs/history.md](../docs/history.md#pinching-10-30--11-02-first-real-robot-grasps-trials-not-counted) |
| `pinching_robot_20261102_113704.mp4`, `pinching_robot_20261102_114857.mp4` | the full composed deploy-UI videos of the 11:37 and 11:48 runs (fixed camera, top view, wrist inputs, live checks), re-encoded at about 2.8× real time | [docs/history.md](../docs/history.md#pinching-10-30--11-02-first-real-robot-grasps-trials-not-counted) |
| `flatten_1104_125556_d01_gold_tracking.gif` | a GOLD flattening demo under the re-aimed camera (4 November, take 125556, demo 1, train split): point tracks and fused jaw tips on the fixed camera | [docs/history.md](../docs/history.md#flattening-after-the-pinching-test-11-02--11-05) |
| `flatten_1104_125556_d01_gold_conversion_qa.gif` | conversion QA video of the same demo (fused jaw tips, hidden-marker estimate, wrist cameras, x / y / z over time) | report Fig. 11 (still) |
| `flatten_1104_125556_d01_pgrasp.gif` | the same demo through both wrist cameras with the causal grasp probability p_grasp (green = held, red = not held; bars = whole demo); a review render of 5 November made before the window was frozen at 0.4 s | [docs/history.md](../docs/history.md#flattening-after-the-pinching-test-11-02--11-05) |

Raw recordings are not included. `media/umi_hand_current.jpg` of the former `egocentric-laundry-folding` repository was
byte-identical to `umi_hands.jpg` and was not kept.
