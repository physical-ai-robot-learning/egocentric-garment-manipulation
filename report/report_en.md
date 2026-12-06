# Contact Timing and Bimanual Spreading in Garment Policies Learned from Wearable Demonstrations

Jeong Hwan Lee · Technical report · 6 December 2026

## Abstract

A low Cartesian trajectory error does not guarantee that a robot arrives with an open jaw, closes on cloth, or retains cloth as its arms separate. This study follows a human demonstration through sensing, calibration, replay, policy learning and deployment on a pair of reBot arms. Fixed-view point tracking reduced hidden-marker position error from about 42 mm with inertial interpolation to 16–19 mm. An audit identified 215 physical diffusion-transformer deployments with transmitted commands. A selected run shows a T-shirt retained as jaw separation increases from 269 to 435 mm. On a separate held-out panel, FoldNet++ adaptation improved closure timing while increasing fingertip error. The discrepancy motivates a physical evaluation with separate acquisition, retention and release outcomes.

**Keywords.** Bimanual manipulation · deformable objects · imitation learning · contact timing

## Introduction

A wearable gripper makes the human hand resemble the robot at the point of contact. It does not make the rest of the system equivalent. The arms have different kinematic constraints, the jaws move with different delays, and a camera attached to a robot wrist looks past a different gripper. In a deformable task a small difference in the first grasp changes what the second hand will encounter. Supervising the endpoints alone can therefore produce an accurate forecast of a demonstration and a poor action on the table.

![A physical DiT deployment on 4 December 2026](figures/observations.jpg)

**Figure 1.** A physical DiT deployment on 4 December 2026. The fabric moves with both jaws during the selected interval. Its beginning and end are 269 and 435 mm apart in the robot telemetry. The clip ends before release. [1]

The central question is where disagreement first becomes observable. The study uses open-loop trajectory replay to inspect calibration and tracking, perturbations of the policy input to inspect camera dependence, and recorded deployments to inspect contact. These experiments answer different questions. They are consequently presented in the order needed to attribute an error, with the distinct data cohorts and hardware evidence identified at each stage. [2, 3, 4]

## Related work and experimental design

Portable demonstration systems such as UMI move data collection away from the robot by giving the human a gripper-like interface. Their treatment of relative actions and inference latency is particularly pertinent here. A relative trajectory can transfer the shape of a motion across embodiments, yet a constant table-height error need not appear in relative coordinates. A compensated trajectory can still miss contact when the arm and jaw execute with different delays. Both failure modes require an independent physical reference. [5, 3, 6]

FlingBot evaluates dynamic cloth unfolding by measuring how much cloth covers the work surface after manipulation. That outcome is measurable even if the fabric follows an unexpected path. Our filmed criterion is earlier in the sequence: a shirt may move with both hands and still settle with little coverage. A masked overhead image after release would connect the present contact study to that established endpoint. [7]

The wearable mechanism is BrikHMP18's HandUMI design. The contribution in this study is the instrumentation, calibration and integration of two such devices with a fixed camera and two physical arms, followed by the experiments that separate label quality from control performance. Diffusion Policy motivates receding-horizon action prediction. X-VLA supplies a contrasting cross-embodiment architecture, and FoldNet++ supplies weights trained for garment manipulation in simulation. The evaluations below do not place these models on a common leaderboard: the data, horizons and outcome definitions differ across experiments. [8, 9, 10, 11]

**Table 1.** Questions, independent observations and units of analysis.

| Question | Observation | Unit |
| --- | --- | --- |
| Does the rig locate a jaw tip? | Held-out camera or pivot residual | Calibration pose |
| Is an action geometrically reproducible? | Human, command and encoder-FK traces | Replay window |
| Does a policy predict contact timing? | Predicted and demonstrated closures | Eligible held-out observation |
| Does cloth follow both jaws? | Paired fixed view and telemetry | Continuous physical interval |

The final row is deliberately stricter than observing simultaneous jaw closure. A closed jaw can be empty. The filmed criterion requires a visible shirt edge or region to continue moving with each jaw while the inter-jaw distance grows. It does not require a flat shirt at the end. This distinction permits affirmative evidence about spreading while leaving whole-task reliability open. [1, 4]

## Metric calibration and pose observability

The person begins with each gripper at a measured start pose. The fixed RGB-D camera is calibrated to the robot base, so table markers allow the transform to be re-established after a camera move. The wrist cameras provide policy observations and the IMUs provide orientation information. A passive jaw encoder supplies aperture. The timestamp at image exposure, rather than the time at which a processed frame arrives, provides the state reference. [2, 6]

![The two wearable acquisition devices](figures/rig.jpg)

**Figure 2.** The two wearable acquisition devices. Their cameras and jaw encoders record local observations and opening. The fixed depth view relates both hands to the calibrated work surface. The underlying HandUMI hardware is credited to its designer. [8, 2]

**Table 2.** Complementary calibration checks. The residuals refer to different measurements and cannot be summed as independent errors. [3]

| Quantity | Observed discrepancy | Independent reference |
| --- | --- | --- |
| Fixed camera to base | 0.98 px held-out reprojection | Five-fold held-out poses |
| Marker rig to jaw tip | 5–7 mm RMS | Independent pivot test |
| Absolute robot jaw at home | 6–9 mm | Physical tape measurement |
| Human-to-robot tool orientation | 2–9° spread | Tool-axis calibration |

A forward-kinematics comparison made with the same incorrect robot model on both sides can be internally consistent. Tape and camera checks identified a modeled fingertip displacement of 89 mm, an arm-mount offset of 70 mm and approximately 3°, and a left second-joint zero correction of −8.4°. The held-out camera residual measures calibration quality after fitting. The tape check tests a different quantity, namely where the robot's jaw actually is. This separation was essential before interpreting centimeter-scale policy errors. [2, 3]

## Recovering contact-centered action labels

At a grasp, the wrist view can become almost entirely fabric. Wrist-camera SLAM achieved errors of 2–14 mm on held-out marker frames where it tracked, yet recovered only 19–48% of all frames and 0–38% of marker-hidden frames around grasps. Joining restarted segments introduced jumps of 40–73 mm. Reporting accuracy only on successful track fragments would omit precisely the intervals on which jaw timing depends. Monocular-inertial scale was also poorly constrained in these recordings: median hand accelerations of 0.07–0.16 m/s² were below measured accelerometer biases of 0.25–0.43 m/s². [3]

The marker-based pipeline instead tracks points on the gripper in the fixed RGB image, lifts them into 3-D using aligned depth, anchors them to visible fiducials and uses inertial rotation across gaps. Hiding visible reference markers on held-out takes created an evaluation where a target position was available even as the estimator was denied that observation. Median error fell from approximately 42 mm with marker/IMU interpolation to 16 mm on the left and 19 mm on the right with point tracking. A later tag-free variant used taped start positions, depth and the resting IMU heading. These are alternative sensing configurations with distinct assumptions. [2, 3, 6]

![A tag-free demonstration reconstructed in the fixed view with wrist observations alongside](figures/tracking.jpg)

**Figure 3.** A tag-free demonstration reconstructed in the fixed view with wrist observations alongside. The example illustrates the coordinate convention and the contact-centered views. It is a human demonstration. [6]

For the first 139 flattening demonstrations, 133 were graded GOLD, five SILVER and one rejected. GOLD required at least 95% tracking, bounded gap duration and no gap at a grasp. Labels were stored before inverse kinematics: on approximately 123,000 arm-frames, converting through IK and back to Cartesian coordinates displaced the target by about 53 mm at the 95th percentile, rising to about 58 mm at grasps. A joint-feasible projection is useful to execute, but using it as supervision would silently redefine the human target. [3]

## Replay as a controlled intervention

The replay test separates three paths in the same robot frame. Let A be the reference human or robotized jaw-tip path, B the forward kinematics of commanded joints, and C the forward kinematics of measured joints. B minus A describes planning and conversion error. C minus B describes tracking error. The analysis aligned C to B by selecting a lag in the interval 0–1.5 s. Relative displacement metrics remove constant offsets, so absolute checks from the calibration study remain necessary. The terms are vector discrepancies. Their scalar RMSE values are not additive. [3]

![Matched human demonstration and robot replay](figures/replay.jpg)

**Figure 4.** Matched human demonstration and robot replay. Comparing both views at the demonstrated time permits localization of jaw closure relative to the cloth and table, independently of the robot's execution speed. [3]

**Table 3.** Full two-arm replay of a 33 s demonstration, executed in about 94 s. Distances in mm are relative to the robotized path used for replay. [3]

| Arm | Position RMSE | Position p95 | Tracking C−B | Planning B−A |
| --- | --- | --- | --- | --- |
| Right | 17.2–17.4 | 35–37 | 12.1–12.3 | 8.6 |
| Left | 29.0–30.3 | 50–51 | 14.5–15.5 | 22.6 |

Writing the discrepancy at an aligned sample makes the possible cancellation explicit. With the same coordinate frame and timestamps, the following identity holds pointwise.

$$
C(t)-A(t)=[C(t)-B(t)]+[B(t)-A(t)].
$$

Single-arm translation strokes passed 16 of 18 parity checks. Two free-motion tests had RMSEs of 13.7 and 14.6 mm. Repeating the same two-arm plan yielded trajectories agreeing within approximately 1 mm, even though the left arm consistently deviated more from its target. Across two replays with the shirt initially 15–20 cm farther away, the jaws closed on the table. A separate replay caught and dragged an edge. The repeatability experiment establishes a stable apparatus for diagnosing error, while the moved-shirt condition establishes the need for visual feedback. [3]

## Policy training and deployment discrepancies

A reduced sleeve-pinching task supplied an interpretable contact test. A DiT trained on 197 pinching demonstrations grasped and pulled the left sleeve on 2 November. On a subsequent bilateral policy, a filmed 7 November interval showed edges held apart before the shirt bunched again later in the run. Those physical trials were unscored. The contrast between the two clips matters: acquiring one edge tests a different feedback sequence from retaining two edges and placing the cloth flat. [12, 1]

**Table 4.** Diagnoses that changed the policy or deployment interface. [6, 13, 14]

| Intervention | Measured observation | Consequence |
| --- | --- | --- |
| Separate arm/jaw timing | Motion delays 58–64 vs 171–173 ms | Schedule each command channel independently |
| Swap vs grey wrist views | X-VLA changed 0–1 vs 18–62 mm | Probe hand identity separately from image use |
| Correct deployment image history | Earlier runner supplied previous and current high-resolution wrist features | Match training-time inputs before timing inference |
| Compare inference implementations | 101 ms with Core ML and 0.3–0.6 mm position difference on three fixed-noise frames | Check parity independently of controller performance |

A wrist-image swap preserves texture and the presence of grippers while changing which view is associated with which arm. Greying removes both identity and image evidence. The small swap effect in one X-VLA checkpoint, together with the larger grey-image effect and the observed arm confusion, is consistent with weak hand binding on those inputs. It does not identify which internal representation caused the error. A follow-up policy explicitly associated wrist features with their own arm. [13, 15]

The November deployment audit also found a mismatch in high-resolution image history. Correcting it reduced Python inference time before the later inference-engine change. The 101 ms measurement and same-noise numerical comparison were made separately from physical task trials. They establish a computational option for faster replanning, without attributing improved grasping to that option. [14]

## Physical deployment and DiT checkpoint selection

For the late-November/December corpus, a deployment required a unique run ID with video, summary and transmitted commands. Reconciliation across the robot and its archive found 3 runs on 29 November, 36 on 30 November, 34 on 2 December, 57 on 3 December and 85 on 4 December. Two human-trajectory replays and older summaries without the dedicated transmission record are outside this denominator. Operator stops and variable initial cloth configurations preclude a common success rate. [4]

**Table 5.** Two checkpoints evaluated on identical 1,882 starting frames from 48 held-out demonstrations. Five DDIM steps and a jaw threshold of 0.40 were held fixed. [4]

| Epoch | Training step | Jaw-close F1 | Mean TCP error |
| --- | --- | --- | --- |
| 47 | 41,595 | 0.490 | 44.26 mm |
| 55 | 48,675 | 0.467 | 43.62 mm |

Moving to epoch 55 reduced trajectory error by 0.64 mm and reduced close-event F1 by 0.023. The two criteria select different checkpoints. Start frames are nested within demonstrations, so the large frame count does not translate into 1,882 independent instances of garment behavior. No paired uncertainty analysis at the demonstration level is available for the small error difference. [4]

The 85 runs on the final date account for 39.5% of the census. Within that date, 73 runs used the eight-GPU DiT family, ten a mixed-data DiT, and two WP406. These are deployment exposures. A family with more recorded executions has more opportunities to yield a visually clear segment even if its per-attempt performance is identical. Checkpoint selection from this video and checkpoint selection from the held-out table must therefore be interpreted separately. [4, 1]

The selected physical interval is from dit_go_20261204_175332, epoch 55. Frames 33–58 cover original UI playback at 3.30–5.90 s and deployment-log time at approximately 19.73–34.53 s. The public 3.92 s clip was exported against camera exposure times at four times real speed. Both sides of the blue shirt move with the jaws as the measured TCP separation grows from roughly 269 to 435 mm. The 166 mm increase is inter-tip separation, not an estimate of cloth strain or flattened area. The segment begins after acquisition and ends before release, leaving both surrounding phases unscored. [1]

## FoldNet++ adaptation and event-conditioned validation

The six-embodiment pretrained FoldNet++ weights were adapted to fixed and wrist views using two RTX 4090 GPUs. Data preparation identified 916 full demonstrations and 282 entries providing partial grasp supervision. The native-speed panel contains seven held-out recordings, 48 demonstrations and 291 observations, of which 189 qualify for timing. A 32-step forecast at 20 Hz spans 1.6 s. Closures within ±100 ms match the demonstrated event. F1 is computed separately for each jaw. [11, 4]

**Table 6.** Event timing and position on the native-speed panel. Left/right TCP errors are means in mm. The available comparison of position spans epochs 8–10. [4]

| Epoch | F1 left | F1 right | Mean F1 | TCP left / right |
| --- | --- | --- | --- | --- |
| 8 | 0.039 | 0.129 | 0.084 | 95.9 / 96.4 |
| 9 | 0.281 | 0.390 | 0.336 | 100.9 / 105.0 |
| 10 | 0.290 | 0.462 | 0.376 | 100.6 / 103.1 |
| 11 | 0.364 | 0.390 | 0.377 | — |

![Bilateral lift-motion agreement on 20 demonstrations selected for positive ground-truth motion](figures/evaluation.png)

**Figure 5.** Bilateral lift-motion agreement on 20 demonstrations selected for positive ground-truth motion. Both predicted jaws must stay closed and both fingertips must sustain at least 2 cm of rise above their reference height for 0.2 s. [4]

Between epochs 8 and 10, the right jaw's mean closure delay dropped from 635 to 237 ms while the mean left and right position errors rose by 4.7 and 6.7 mm. Between epochs 10 and 11, mean F1 scarcely changed, although the two jaws moved in opposite directions and the number of sustained-rise matches increased from 10 to 13. All ten earlier matches were retained. The timing average can therefore conceal both arm-specific change and a change in bimanual sequence agreement. Playback speed and training duration changed together, precluding attribution to either alone. [4]

## Discussion

The results identify two different paths from good tracking to poor contact. The first occurs before training. Marker visibility is selective, kinematic projection can move an apparently valid target by several centimeters, and a repeatable arm can reproduce the wrong contact point. The second occurs in the learned feedback loop. A model can respond to wrist images without preserving hand identity, or reduce average position error while closing less accurately. These mechanisms are supported by different tests and call for different interventions. Recalibrating a rig would not resolve hand confusion. Changing a network would not repair an incorrect table frame. [3, 13, 4]

### Scope of inference

The full-chain physical evidence comes from one setup and one demonstrator. The 215 deployments document activity, whereas the selected interval establishes the occurrence of retained spreading. Neither supplies a frequency estimate for final flatness, successful release or a completed fold. The FoldNet++ sustained-rise panel was selected on positive human motion. It does not identify false positives when the person did not lift, nor can a predicted closed jaw prove fabric retention. The DiT and FoldNet++ tables use different horizons and populations. Their absolute errors should not be interpreted as a head-to-head comparison. [4, 1]

### A discriminating next experiment

A prospective comparison would assign matched initial cloth layouts to both policies and balance checkpoint order within layout. Each attempt should have a start identifier, termination reason and unedited outcome recording. Separate labels for initial acquisition, bilateral retention, increase in spread, release and post-release flatness would show whether a gain in early contact survives to task completion. Independent image annotation could be paired with telemetry to resolve disputed contacts. This design is proposed. It adds no trials to the present record.

## Conclusion

Calibrated wearable demonstrations supported physical bimanual spreading and exposed measurable differences between positional, temporal and contact criteria. The strongest checkpoint under one criterion need not be the strongest under another. A staged evaluation makes these disagreements inspectable and identifies the physical outcome that still needs to be counted.

### Data and code availability

Selected media, calibration procedures, dated evaluation tables and the LaTeX manuscript are public. Access to the training implementation may be requested through the repository. [1, 2, 4]

## References

1. [J. H. Lee, “Bimanual spread on 4 December and recording coordinates,” project record, 2026.](https://github.com/physical-ai-robot-learning/egocentric-garment-manipulation/blob/main/media/README.md#bimanual-spread-on-4-december-2026)

2. [J. H. Lee, “World frame, sensor synchronization and jaw-tip reconstruction,” project record, 2026.](https://github.com/physical-ai-robot-learning/egocentric-garment-manipulation/blob/main/docs/pipeline.md)

3. [J. H. Lee, “Garment trajectory replay and policy results,” project record, 2026.](https://github.com/physical-ai-robot-learning/egocentric-garment-manipulation/blob/main/docs/results.md)

4. [J. H. Lee, “Garment deployment census and native-speed checkpoint evaluations,” project record, 2026.](https://github.com/physical-ai-robot-learning/egocentric-garment-manipulation/blob/main/docs/status_2026-12-06.md)

5. [C. Chi et al., “Universal Manipulation Interface: In-the-Wild Robot Teaching Without In-the-Wild Robots,” Robotics: Science and Systems, 2024.](https://umi-gripper.github.io/)

6. [J. H. Lee, “Garment deployment and timing adjustments, 12 November,” project record, 2026.](https://github.com/physical-ai-robot-learning/egocentric-garment-manipulation/blob/main/docs/status_2026-11-12.md)

7. [H. Ha and S. Song, “FlingBot: The Unreasonable Effectiveness of Dynamic Manipulation for Cloth Unfolding,” CoRL 2021, PMLR 164, 2022.](https://flingbot.cs.columbia.edu/)

8. [BrikHMP18, “HandUMI,” open-source hand-worn parallel-jaw gripper design, murobotics-ai.](https://github.com/murobotics-ai/handumi-hw)

9. [C. Chi et al., “Diffusion Policy: Visuomotor Policy Learning via Action Diffusion,” Robotics: Science and Systems, 2023.](https://diffusion-policy.cs.columbia.edu/)

10. [J. Zheng et al., “X-VLA: Soft-Prompted Transformer as Scalable Cross-Embodiment Vision-Language-Action Model,” arXiv:2510.10274, 2025.](https://arxiv.org/abs/2510.10274)

11. [Y. Chen, Z. Wei, B. Xiao, Z. Zhang and H. Wang, “FoldNet++: A Large-Scale Synthetic Dataset for Robotic T-Shirt Folding and Unfolding,” Conference on Robot Learning, 2026.](https://pku-epic.github.io/FoldNetXX/)

12. [J. H. Lee, “Garment policy development and recorded bilateral execution on 7 November,” project record, 2026.](https://github.com/physical-ai-robot-learning/egocentric-garment-manipulation/blob/main/docs/status_2026-11-07.md)

13. [J. H. Lee, “Wrist-view probes and physical deployment observations,” project record, 2026.](https://github.com/physical-ai-robot-learning/egocentric-garment-manipulation/blob/main/docs/status_2026-11-18.md)

14. [J. H. Lee, “Rebuilt collection and corrected deployment input,” project record, 2026.](https://github.com/physical-ai-robot-learning/egocentric-garment-manipulation/blob/main/docs/status_2026-11-28.md)

15. [J. H. Lee, “Table height, state representation and wrist identity tests,” project record, 2026.](https://github.com/physical-ai-robot-learning/egocentric-garment-manipulation/blob/main/docs/status_2026-11-23.md)
