# Garment manipulation development record

The dated experiments below track changes in sensing, replay, training and deployment. [Project overview](../README.md) · [English paper](../report/report_en.pdf)

## What changed and why (short decision log)

| date | finding | change |
|---|---|---|
| 10-21/23 | wrist-camera SLAM (MASt3R, ORB-SLAM3) loses tracking exactly at grasps | absolute markers + depth from the fixed camera, then fixed-camera point tracking, become the pose source |
| 10-24 | markers fix the absolute error; adding IMU acceleration made it worse | fusion variant Cg: CoTracker + markers, IMU acceleration only inside gaps |
| 10-26 | IK → FK labels move the target most at grasps | the label is the Cartesian pose before IK; IK is a checker offline and the executor online |
| 10-29 | the table-clearance step lifted 44 % of label frames | label F: fused human jaw tip, no clamp or lift; limits belong to deployment |
| 10-29 | human demonstrations are faster than the arms can follow | time-stretched copies of the data set |
| 10-29 | video jaw labels disagree with the jaw | the jaw servo is back on the UMI as a torque-off encoder (`laundry_jaw.from_motor`) |
| 10-30 | the policy copied the jaw state from its observation | jaw state masked in training and deploy (`GRIP_STATE_MASK=1`) |
| 11-04 | point-tracking gaps inside demos | split by the longest gap inside the trimmed window, gated loss masks |
| 11-05 | a closed jaw does not say whether cloth is held | wrist-camera grasp labels → p_grasp in the jaw slots of the state (`PGRASP`) |
| 11-06 | the human-trained grasp classifier calls the robot's closed empty jaws "held" (0.97 / 0.94) | on the robot, p_grasp = jaw state (closed → 1) until a robot-domain classifier exists |
| 11-06 | on the robot the 0.3× policy looked better than the 1.0× one (uncounted) | keep the 0.3× time-stretch for flattening |
| 11-06 | the robot jaw closed late (jaw ~110 ms slower than the arm) | UMI-style latency matching in the deploy |
| 11-07 | IK pinned at a joint limit sent an arm to a twisted closest pose | that arm holds its last joints instead |
| 11-10 | a second policy family on the same data | X-VLA from our SoftFold checkpoint, then a daily continual schedule |
| 11-11 | relative actions and the task-anchor state do not need absolute marker poses | all tags removed; L-tape start marks, IMU heading at rest, start seed from depth |
| 11-13 | an old per-take conversion had put training demos into the 12 November validation set | sets rebuilt, the X-VLA run restarted; p_grasp gets its own state slots |
| 11-15 | X-VLA stopped improving (49–50 mm) once its learning rate was near zero | continue on more data with a restarted schedule: 36.7 mm |

Earlier decisions (robot model corrections, controller model, continuous warps instead of clipping) and the reasons:
[history](history.md#what-was-hard-and-what-i-changed); dated narrative from replay to flattening:
[docs/history.md](history.md).

<a name="status-28-november-2026"></a>
## Experiments through 28 November

> **What works, and how it was measured**
> * **Replay (10-08 → 10-22).** Two-arm replay of one 33 s demo is deterministic (≈1 mm between runs) and the jaws
>   close at the human's height and time; the robot grasps and drags the cloth, but folding by replay does **not**
>   succeed. Measured against the fixed camera, a tape measure and the robot encoders ([results](results.md)).
> * **Training data (10-26/27).** 300 successful flattening demonstrations are converted into graded,
>   Cartesian-before-IK training labels; pose from fixed-camera point tracking anchored by the markers, not wrist SLAM.
> * **First policies on the robot (10-28 → 11-01).** DiT and X-VLA fine-tuned on the 281 GOLD demos approach the cloth,
>   stop short of it and close the jaws early. Recorded causes and the data fixes that followed:
>   [history](history.md#first-policies-on-the-robot-and-what-they-exposed-in-the-data-october-28--november-1).
> * **Pinching (2 November).** In a reduced test (pinch one sleeve with the left hand), a DiT fine-tuned on 197
>   pinching demonstrations (checkpoint at 50 epochs) grasped the sleeve and pulled it. Successful grasps were
>   observed in real-robot trials on 2 November; **trials were not counted**. After a miss the policy grabs elsewhere
>   instead of retrying (the data have no recovery demonstrations).
> * **Flattening after the pinching test (11-02 → 11-05).** FLAT149 (UMI cloth-folding recipe) and, under the camera
>   re-aimed on 3 November, FLAT250 (250 train demos, split by the tracking gaps inside each demo): held-out score
>   72 → 52 mm by epoch 13. Because the jaw servo has no load signal, a wrist-camera classifier estimates per frame
>   whether a closed jaw holds the cloth (p_grasp; 3–5 November). No counted robot trials of these policies yet.
> * **Flattening with p_grasp on the robot (11-05 → 11-07).** FLAT-PGRASP: the FLAT250 recipe on the data of 3–5
>   November (train 301 / val 46 / test 45 demos), p_grasp in the jaw slots of the state. At 0.3× time-stretch the
>   held-out score reached 46.04 / 46.61 mm (val / test, epoch 53). On the robot (6 November) the 0.3× policy looked
>   better than the same recipe at 1.0×, and on 7 November both jaws took the shirt edges and spread it between the arms
>   ([interim report below](#latest-robot-run-interim-report-7-november)); the shirt is not laid flat yet. On the robot,
>   p_grasp comes from the jaw state, not the wrist camera: the human-trained classifier calls the robot's closed empty
>   jaws "held". Robot runs were not counted.
> * **Latency on the robot (11-06).** The robot closed its jaws late. Measured command-to-motion delay: arm 58–64 ms,
>   jaw 171–173 ms; following UMI, commands are now sent ahead by these delays and the state is taken at image capture.
> * **A second policy family: X-VLA on the same data (11-10 →).** Fine-tuned from our SoftFold X-VLA checkpoint (650k)
>   with a new domain id, on 398 and then 416 training demos (tag-free days included). On the same held-out anchors as
>   the DiT, its jaw-tip error 16 rows ahead fell from 49.0 / 48.8 mm (val / test, first run, stuck once the learning rate
>   was near zero) to **36.7 / 36.3 mm** after the schedule was restarted on more data, against 38.5 / 36.8 mm for the
>   DiT and 54.6 / 54.9 mm for holding still; 32 rows ahead 64.9 / 65.6 vs 72.6 / 68.3 mm (11-16).
> * **Offline error did not predict the robot (16 → 18 November).** On the robot the best offline X-VLA checkpoint did not do
>   the human's motions (the left arm did the human right hand's opening move). Swapping its left and right wrist images
>   changed its prediction by 0–1 mm, greying them by 18–62 mm: it uses the wrist views but cannot tell which arm each
>   belongs to; the DiT, probed the same way, changed by 80–109 mm. Next, with 50 deliberate failure-and-repair
>   demonstrations and all data rebuilt at 0.5× (537 training demos), a **wrist-primary flow policy** (each wrist camera
>   bound to its arm, the fixed camera gated and dropped in half the samples, an auxiliary training-only head predicting
>   future wrist-camera features) reached 52.4 / 52.0 mm (val / test, 32-row error) against 83.1 / 81.7 mm for holding
>   still. On the robot (18 November, uncounted) its jaws closed on the cloth, but the hands drifted back as the window
>   light faded (wrist-image brightness −37 %; a per-run gain fixed the drift offline) and the right jaw rarely opened,
>   because the policy reads the jaw from the wrist image and the robot jaw looks closed to it.
>   [Status note 11-18](status_2026-11-18.md).
> * **First training on the new collection running; faster inference (27 → 28 November).** The training set is final at
>   236 demos (not 234; 2 more of the last take of 27 November kept after review). A 100-epoch fine-tune of the
>   high-resolution wrist DiT on it passed epoch 58 on 28 November; no validation result yet. On the robot computer, a
>   deploy mismatch was fixed (the previous step's high-resolution wrist image was also fed to the model, probably in
>   every robot test since 23 November), and running the encoders and the DiT through Core ML cut one inference from
>   844 ms to 101 ms (positions within 0.3–0.6 mm of PyTorch on 3 frames); not yet on the robot.
>   [Status note 11-28](status_2026-11-28.md).
> * **The first training set of the new collection (26 → 27 November).** No policy was trained or run in this period.
>   The factor graph is now tag-first (tags dominate, point tracks bridge gaps and are rejected when they drift to the
>   other hand; wrong-arm jumps 2 → 0): with tags hidden in 2 s windows of the same demos, the 90th-percentile error fell
>   from 47.5 to 42.1 mm (left) and from 58.2 to 48.7 mm (right); it gives no gain on untagged data. The fixed colour
>   camera had recorded at 848×480 throughout (the metadata said otherwise) and now records 1920×1080. The right jaw servo had stopped
>   reporting for 106 of 128 demos of 26 November; a small image model reading the jaw from the wrist camera recovered
>   it (mean absolute error 0.017, all 17 closings and openings detected on 4 held-out demos). Jaw labels are now binary
>   at 0.3. After review of every video, 234 demos of 26 and 27 November form the training set (236 after the last take, see 11-28); 25 November gives
>   validation and test (15 / 15). The planned held-out test of the factor graph was not run: its take went into training.
>   [Status note 11-27](status_2026-11-27.md).
> * **High-resolution wrist input, a scripted grasp test, and a data restart (23 → 26 November).** A DiT with
>   higher-resolution wrist inputs and a grasp-goal head barely uses the added detail: native vs blurred wrist images
>   56.36 vs 56.39 mm, and blurring a labelled seam moves the predicted path by a median 0.54 mm. Around grasps it catches
>   93 / 90 % of the human's jaw closings (±200 ms) on training anchors but 48 / 54 % on validation, and sampling around
>   grasp moments did not change this: the gap is generalization. With a redone camera-to-robot calibration (about
>   3–7 mm right, 1 cm left), a **scripted grasp at a point clicked by a person** held the cloth in **4 of 9** recorded
>   trials (right 3 of 4, left 1 of 5); this tests the robot side, not a policy. 72 of 100 demos of 25 November failed
>   conversion, so collection changed: fixed camera at 29.9 Hz (was about 12 Hz), wrist video at 1920×1080, and one
>   AprilTag back on each hand unit (jaw-tip distance to the tag measurement 28 → 11 mm left, 40 → 13 mm right on one take, partly
>   circular and worse on a larger take). A GTSAM factor graph fusing IMU, depth-lifted point tracks and tags reduced
>   the error inside simulated tracking gaps (25.9 → 19.8 mm left, 29.7 → 25.1 mm right, development take only; no held-out test, see 11-27). Earlier
>   demos are no longer used for training; 113 tagged demos were recorded on 26 November.
>   [Status note 11-26](status_2026-11-26.md).
> * **First robot tests of the 34-D DiT and X-VLA; where the DiT grasps (23 November).** In uncounted deploy tests, a
>   start-state mismatch first kept the right arm away (the deploy read a closed, empty jaw as "holding"; fixed). X-VLA did
>   not approach the shirt although its deploy output equals its offline output, and it is no longer pursued for this
>   task. Offline, the DiT follows the human's grasp point only shortly before the grasp: on 247 validation grasps it
>   closes within a median 17.8 mm of it when starting 0.5 s before, but only 20.2 % of its plans come within 20 mm from
>   1.5 s before. The demonstrations do not grasp one defined seam point (operator marks lie a median 34 px from where the
>   human grasped), and the current wrist features separate a marked seam point from cloth only weakly (AUC 0.585; 0.82
>   from a native-resolution crop). A DiT with higher-resolution wrist inputs and a grasp-goal head is being prepared.
>   [Status note 11-23](status_2026-11-23.md), Secs. 7–9.
> * **The robot table, a 34-dimensional state, and X-VLA repaired (19 → 23 November).** Deploy tests (not scored) found
>   the robot table 24.8 / 22.2 mm above the data's table, and that each arm's own wrist camera decides how far it goes
>   down. A DiT whose state adds the jaw-tip height above the table and the jaw opening, with cross-attention to CLIP
>   patch tokens, trained on a 0.7× rebuild of the data, reaches **75.8 mm** on 574 validation anchors (moving segments,
>   5 integration steps), against 81.0 mm for X-VLA (now with a learned embedding per wrist view, so it binds each wrist
>   camera to its arm), 86.5 mm for an X-VLA fine-tuned from the public folding checkpoint and 123.6 mm for holding still.
>   [Status note 11-23](status_2026-11-23.md).
> * **Collection without markers (11-11 → 11-25; tags back from 11-26).** The policy acts in relative motion, so its labels need a start pose and a
>   heading, not absolute marker poses. All AprilTags were removed (hand units and table start tags); demos start on black
>   L tapes and the pose chain takes its start seed from depth and its heading from the IMU at rest. On a tagged take
>   processed without its tags, the jaw-tip error against the tags is 17 mm (left) and 9–14 mm (right). Training
>   demos without markers: 43 (11-11), 52 (11-12), 18 (11-13).
>
> **What is not shown:** no success rate (no robot trials were counted, for replay or for any policy); one setup, one
> demonstrator; flattening is not finished and folding is not achieved. Details: status notes
> [11-12](status_2026-11-12.md) (11-06 → 11-12), [11-16](status_2026-11-16.md) (X-VLA, 11-13 data) and
> [11-18](status_2026-11-18.md) (robot runs of 16–18 November, wrist-primary policy) and
> [11-23](status_2026-11-23.md) (robot table, 34-D state DiT, repaired X-VLA, robot tests, where the DiT grasps), [11-26](status_2026-11-26.md) (high-res wrist DiT, scripted grasp test, data restart), [11-27](status_2026-11-27.md) (tag-first factor graph, jaw recovery, training set), [11-28](status_2026-11-28.md) (236 demos, training running, Core ML inference).

### Latest robot run (interim report, 7 November)

![Flattening policy on the robot, run 165051](../media/flatten_policy_rollout_20261107_165051.gif)

*FLAT-PGRASP at 0.3× (checkpoint at epoch 77) on the robot, run 165051, fixed camera, first 97 s, one frame per control
cycle (~1.3 s), shown at about 6×. Starting from a crumpled shirt, both jaws take an edge within about 25 s, spread the
shirt between the arms and keep it spread; later in the run the shirt bunches up again. This is an interim progress
report, not a result: the clip is the clearest of 27 runs that day, and **the runs were not counted or scored**, so it
shows what the policy can do, not how often it does it. Details: [status note](status_2026-11-07.md).*

### Tag-free conversion (12 November)

![Tag-free jaw-tip tracking, take 20261112_135910 demo 2](../media/tagfree_20261112_135910_d02.gif)

*A flattening demonstration recorded after all AprilTags were removed (take 20261112_135910, demo 2, graded GOLD, train
split), converted by the tag-free chain. Left: fixed camera with each jaw-tip pose (blue = left, orange = right; red = x,
green = z axis, 5 cm) and its recent path; right: the two wrist cameras. The start pose comes from the black L tapes and the
resting units in depth, the heading from the IMU at rest. About 2× real time. [MP4](../media/tagfree_20261112_135910_d02.mp4) ·
[status note](status_2026-11-12.md) §4.*

**Research question.** *If a robot simply replays the converted human motion, open loop, does it do what the human
did?* Replay exercises every stage at once (calibration, pose, jaw state, robotization, IK, timing, control), puts
human, robot command and measured robot motion on one clock and in one frame so that errors can be attributed to a
stage, and fails visibly. The same converted data then become policy training labels.
Motivation and subsidiary questions: [history](history.md#motivation-and-research-question).

<a name="physical-robot-and-policy-evaluation--6-december-2026"></a>
## Earlier evaluation on 6 December

This snapshot covers the initial evaluation through epoch 10. The December evaluation above includes the subsequent epoch 11 measurements and the newly reviewed clip.

**On hardware**, 215 DiT runs from 29 November through 4 December have a video, a run summary and a command log.
Operators stopped many runs and grasp outcomes were unscored. For a filmed example of contact, the earlier sleeve
test shows the robot closing its left jaw on the garment and pulling it. [Physical robot clip](../media/pinching_robot_20261102_113704.mp4)

**On held-out human demonstrations**, a FoldNet++ fine-tune reproduced a sustained 2 cm rise of both closed grippers
in 10 of 20 selected examples at epoch 10, up from 4 of 20 at epoch 8. These are predicted fingertip motions.
The experiments also compare when each jaw closes and how closely each hand follows its demonstrated trajectory.
[December results, evaluation criteria and hardware run counts](status_2026-12-06.md)
