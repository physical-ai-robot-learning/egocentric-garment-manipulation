# Contact Timing and Bimanual Spreading in Garment Policies Learned from Wearable Demonstrations

Jeong Hwan Lee · 6 December 2026

## Abstract

This study examines whether agreement with a human hand trajectory is sufficient for selecting a policy that must maintain bilateral cloth contact. A wearable demonstration system reconstructs Cartesian jaw-tip actions in the base frame of two reBot arms. A deployment audit identifies 215 physical diffusion-transformer runs with transmitted commands. In one filmed interval, both jaws retained a T-shirt as their separation increased from 269 to 435 mm. In a separate offline evaluation, adaptation of FoldNet++ increased mean jaw-close F1 from 0.084 to 0.376 between epochs 8 and 10 while increasing positional error for both arms. On 20 positive human demonstrations, the number of predicted sustained bilateral rises reached 13 at epoch 11. The results establish a physical example of spreading and a disagreement between checkpoint criteria. Hardware task success remains unquantified.

Bimanual manipulation · imitation learning · deformable objects · contact timing

![Figure 1](figures/observations.jpg)

Figure 1. A physical reBot rollout on 4 December 2026. From left to right, the jaws hold opposite edges, the arms separate, and the fabric follows both jaws. The endpoints are 269 and 435 mm apart according to robot telemetry. The selected interval ends before release. [1]

## 1. Introduction

T-shirt spreading couples two distinct control problems. The grippers must approach the intended parts of a deformable object and close early enough to retain them as the arms separate. A position prediction can be close to a demonstrated hand path while missing the brief opportunity to acquire fabric. Conversely, a correct close command is insufficient when the gripper arrives at the wrong location. This study asks how those partial criteria behave in a system trained from human demonstrations.

The contributions are a calibrated wearable-to-robot action pipeline, a traceable physical observation of bilateral spreading, and checkpoint comparisons that score contact timing separately from Cartesian motion. The unit of analysis differs across these contributions. A hardware run records commands and their visible consequences. An offline observation compares a forecast with a human demonstrator. [2, 3]

## 2. Related work

The Universal Manipulation Interface records demonstrations with portable grippers and aligns action representation and execution latency across embodiments. HandUMI provides the hand-worn parallel-jaw design used here. This study adapts the sensing and pose reconstruction to bimanual cloth manipulation, where a wrist camera may see little beyond the garment at contact. [4, 5]

Diffusion Policy represents actions as a conditional sequence and executes them in a receding horizon. FoldNet++ provides a large synthetic garment corpus and pretrained weights spanning multiple embodiments. The present experiments use these approaches to investigate adaptation to a particular camera arrangement and physical arm pair. [6, 7]

## 3. System and action representation

Both wrists carry cameras and IMUs, and passive jaw encoders measure opening. In the marker-based pipeline a fixed RGB-D camera tracks points on each gripper. Fiducials anchor each pose, aligned depth gives metric position, and inertial orientation bridges short visual gaps. Table markers establish the camera-to-robot transform after a camera move. Measurements share a clock so that each image is associated with the state at exposure. The learning target is the Cartesian jaw-tip pose before inverse kinematics. During physical execution the controller converts the predicted poses into arm commands. [2]

An open-loop replay repeatedly followed one path to within approximately 1 mm, yet displaced cloth caused a closure on the bare table. Time alignment was also consequential. Measured command-to-motion delay was 58–64 ms for the arms and 171–173 ms for the jaws. Execution compensated each channel separately. These tests isolate spatial and temporal discrepancies that policy training would otherwise absorb. [8, 9]

### 3.1 Cross-view diagnosis during deployment

A wrist-image perturbation provided a targeted test of the policy interface. Exchanging left and right wrist images shifted one X-VLA checkpoint's predictions by only 0–1 mm; replacing the views with grey images shifted them by 18–62 mm. The model thus responded to wrist imagery while showing weak sensitivity to hand identity in this probe. Subsequent experiments bound each wrist view to its own arm and tested table-relative state. Separately, restarting labelled collection and correcting the image supplied at deployment addressed errors that could survive an offline comparison. These are chronological interventions, without a factorial ablation that isolates their effects. [10, 11, 12]

## 4. Experimental protocol

### 4.1 Physical deployments and video selection

A distinct deployment required a run ID, recording, summary and command-transmission log. Deduplication across the robot and archive gave 3, 36, 34, 57 and 85 runs on 29 November, 30 November and 2–4 December, respectively. The 4 December recordings were reviewed for bilateral cloth retention, increasing jaw separation and visible fabric motion without manual intervention during the selected segment. Run dit_go_20261204_175332, checkpoint 048675, met these criteria. The segment covers original UI frames 33–58. Export at 4× camera time yields a 3.92 s clip. [3, 1]

### 4.2 Offline checkpoint comparisons

For the DiT comparison, 1,882 start frames from 48 held-out demonstrations were evaluated with five DDIM steps and a 0.40 jaw threshold. For FoldNet++, adaptation started from the released six-embodiment weights on two RTX 4090 GPUs. Data preparation identified 916 full demonstrations and 282 grasp-only entries eligible for training. The native-horizon validation panel covered seven held-out recordings, 48 demonstrations and 291 observations, including 189 eligible for timing. A 32-step forecast at 20 Hz spans 1.6 s. [3, 7]

$$
F_1 = 2TP/(2TP+FP+FN)
$$

A predicted jaw closure matches a demonstrated closure within ±100 ms. Mean F1 averages the independently evaluated left and right jaws. For bilateral lift-motion agreement, both predicted jaws must remain closed while both fingertips sustain a table-relative rise of at least 2 cm for 0.2 s. One forecast is scored for each of 20 demonstrations selected because the person performed that motion. [3]

## 5. Results

The DiT criteria ranked the two candidate checkpoints differently. At epoch 47, close-event F1 was 0.490 and mean tool-center-point (TCP) trajectory error was 44.26 mm. At epoch 55 the corresponding values were 0.467 and 43.62 mm. Epoch 55 produced the spread in Fig. 1. Its physical demonstration establishes feasibility for this instance, while the relative hardware performance of the checkpoints remains unknown. [3, 1]

**Table 1.** Native-horizon FoldNet++ evaluation. Positional errors are mean TCP errors (mm). Columns L and R denote the arms. The position analysis here covers epochs 8–10. [3]

| Epoch | F1 L | F1 R | TCP L | TCP R |
| --- | --- | --- | --- | --- |
| 8 | 0.039 | 0.129 | 95.9 | 96.4 |
| 9 | 0.281 | 0.390 | 100.9 | 105.0 |
| 10 | 0.290 | 0.462 | 100.6 | 103.1 |

The right jaw's mean closure delay decreased from 635 to 237 ms from epoch 8 to 10. Both arms incurred higher positional errors (Table 1). At epoch 11 the left and right close-event F1 values were 0.364 and 0.390, yielding a mean of 0.377. The lift-motion criterion continued to improve despite little change in mean F1 from epoch 10. [3]

![Figure 2](figures/evaluation.png)

**Fig. 2.** Bilateral lift-motion agreement on the same 20 positive human demonstrations. At epoch 11, all ten matches from epoch 10 were retained. These are predicted motions from held-out human recordings. [3]

## 6. Discussion and limitations

Agreement with a human trajectory, timely closure and sustained cloth retention describe different events. A policy selection procedure that optimizes one scalar position metric discards information about the contact sequence. Equally, a rise in predicted fingertips can occur with empty grippers. Reporting each outcome with its denominator makes those ambiguities visible.

The 215 physical runs had variable initial states and operator stops. A selected video cannot estimate prevalence. The positive-only lift panel cannot estimate false-positive rates. Playback speed changed from 0.5× to 1× as fine-tuning continued between epochs 8 and 10, preventing causal attribution to speed. The DiT and FoldNet++ panels also have different sampling and scoring rules. A prospective hardware comparison would require matched initial states and per-attempt labels for grasp, retained spread and release. [3]

## 7. Conclusion

A demonstration-trained DiT produced a filmed bilateral spread on a physical reBot. In held-out human data, jaw timing and positional accuracy favored different checkpoints. Evaluating them separately gives a more informative account of contact-rich manipulation and specifies what a subsequent controlled hardware trial must measure.

## Data and code availability

The public repository contains the selected video, calibration description and dated evaluation records. The raw collection and training implementation have restricted access. [1, 2, 3]

## References

1. [J. H. Lee, “Bimanual spread on 4 December and recording coordinates,” project record, 2026.](https://github.com/physical-ai-robot-learning/egocentric-garment-manipulation/blob/main/media/README.md#bimanual-spread-on-4-december-2026)

2. [J. H. Lee, “World frame, sensor synchronization and jaw-tip reconstruction,” project record, 2026.](https://github.com/physical-ai-robot-learning/egocentric-garment-manipulation/blob/main/docs/pipeline.md)

3. [J. H. Lee, “Garment deployment census and native-speed checkpoint evaluations,” project record, 2026.](https://github.com/physical-ai-robot-learning/egocentric-garment-manipulation/blob/main/docs/status_2026-12-06.md)

4. [C. Chi et al., “Universal Manipulation Interface: In-the-Wild Robot Teaching Without In-the-Wild Robots,” Robotics: Science and Systems, 2024.](https://umi-gripper.github.io/)

5. [BrikHMP18, “HandUMI,” open-source hand-worn parallel-jaw gripper design, murobotics-ai.](https://github.com/murobotics-ai/handumi-hw)

6. [C. Chi et al., “Diffusion Policy: Visuomotor Policy Learning via Action Diffusion,” Robotics: Science and Systems, 2023.](https://diffusion-policy.cs.columbia.edu/)

7. [Y. Chen, Z. Wei, B. Xiao, Z. Zhang and H. Wang, “FoldNet++: A Large-Scale Synthetic Dataset for Robotic T-Shirt Folding and Unfolding,” Conference on Robot Learning, 2026.](https://pku-epic.github.io/FoldNetXX/)

8. [J. H. Lee, “Garment trajectory replay and policy results,” project record, 2026.](https://github.com/physical-ai-robot-learning/egocentric-garment-manipulation/blob/main/docs/results.md)

9. [J. H. Lee, “Garment deployment and timing adjustments, 12 November,” project record, 2026.](https://github.com/physical-ai-robot-learning/egocentric-garment-manipulation/blob/main/docs/status_2026-11-12.md)

10. [J. H. Lee, “Wrist-view probes and physical deployment observations,” project record, 2026.](https://github.com/physical-ai-robot-learning/egocentric-garment-manipulation/blob/main/docs/status_2026-11-18.md)

11. [J. H. Lee, “Table height, state representation and wrist identity tests,” project record, 2026.](https://github.com/physical-ai-robot-learning/egocentric-garment-manipulation/blob/main/docs/status_2026-11-23.md)

12. [J. H. Lee, “Rebuilt collection and corrected deployment input,” project record, 2026.](https://github.com/physical-ai-robot-learning/egocentric-garment-manipulation/blob/main/docs/status_2026-11-28.md)
