# Learning when to close the jaws on a T-shirt
Jeong Hwan Lee · Technical report · 6 December 2026

## Abstract
A wearable gripper can record where a person moved. Teaching a two-arm robot to spread cloth also requires knowing when each jaw closed, whether fabric stayed between the fingers and how the cloth moved afterward. I built a pipeline that reconstructs both jaw tips from human demonstrations and tests the resulting policies on a physical reBot. In a 4 December deployment, both grippers held the blue shirt as their separation increased from about 269 to 435 mm. Across 215 logged physical DiT runs, outcomes were unscored. On held-out human motion, a separate FoldNet++ adaptation improved jaw timing while increasing position error. These observations motivate scoring contact and trajectory quality separately. [1, 2]

![Real reBot carrying a shirt between both grippers](../media/bimanual_spread_20261204_175332.gif)
Figure 1. Start, middle and end of the selected spread on 4 December. A fixed overhead view shows the fabric moving with both grippers. The linked 3.92 s clip plays at 4× capture time. Endpoint spacing is derived from robot telemetry. [2]

## Recording human action in the robot frame
Two hand-worn grippers are based on BrikHMP18's HandUMI design. I adapted their sensing and calibration, combining wrist cameras, IMUs and jaw encoders with a fixed RGB-D view. Wrist cameras often face the cloth at contact and lose the table features needed for reliable visual odometry. In the marker-based pipeline I track points on each gripper in the fixed view, recover their depth, anchor pose to fiducials and use inertial orientation to bridge short gaps. A common clock ties motion to the instant an image was captured. Table markers establish the shared robot frame after a camera move. [3, 4]

The training target is each jaw tip's Cartesian pose before inverse kinematics. This permits a direct comparison in millimeters and defers the robot's joint solution to execution. Open-loop replay tested calibration separately from learning. One replay repeatedly traced the same path to within about 1 mm, yet changing the shirt position made the jaws close on bare table. Geometric repeatability alone cannot recover from a displaced object. [3, 5]

<!-- page -->

## From a trajectory to physical contact
I ran receding-horizon policies on two reBot B601-DM arms using a fixed camera and both wrist views. The arm and jaw respond at different rates. Measured command-to-motion delays were 58–64 ms for the arms and 171–173 ms for the jaws. Commands were therefore issued ahead of the desired movement, with observations aligned to image time. Earlier tests exposed additional errors that a trajectory score can hide. Swapping left and right wrist images changed one X-VLA checkpoint's predictions by only 0–1 mm, despite the 18–62 mm change when the images were greyed. Its physical behavior confused the hands. [3, 6]

| Deployment date | Distinct DiT runs with sent commands |
|---|---|
| 29 and 30 November | 3 and 36 |
| 2 and 3 December | 34 and 57 |
| 4 December | 85 |
| Total | 215 |

Each counted run has a summary, recording and transmission log. Reconciled run IDs remove duplicates between the robot and its archive. Initial conditions varied and some trials ended with an operator stop. The selected run, dit_go_20261204_175332, used DiT checkpoint 048675. Source frames 33–58 show a continuous spread without a visible intervention. The robot log spans roughly 19.73–34.53 s from run start. A crop removes the dashboard. This is evidence of a bimanual spread in one interval. The shirt's final flatness, release and folding outcome were not scored. [1, 2]

## Choosing a DiT checkpoint
On 1,882 starting frames from 48 held-out demonstrations I compared two checkpoints from the eight-GPU run, with five DDIM steps and the same 0.40 jaw threshold. Epoch 47 had the higher jaw-close event F1 (0.490 vs 0.467). Epoch 55 gave lower mean TCP trajectory error (43.62 vs 44.26 mm) and produced the filmed segment. One selected segment cannot rank the checkpoints on hardware. The two offline rankings disagree even before a physical trial. [1]

<!-- page -->

## FoldNet++ adaptation and native-speed validation
I fine-tuned the released six-embodiment FoldNet++ weights on two RTX 4090 GPUs using the fixed and wrist views at recorded resolutions. Data preparation identified 916 full demonstrations and 282 grasp-only entries eligible for training. Partial entries supply contact supervision where a full motion is unavailable. At 20 Hz the 32-step prediction spans 1.6 s. The held-out panel covered seven recordings, 48 demonstrations and 291 observations. Of these, 189 were eligible for native-speed timing. The evaluator counted a predicted closure within ±100 ms of a demonstrated closure as a timing match. [1, 7]

| Epoch | Left / right close F1 | Mean F1 | Left / right TCP error |
|---|---|---|---|
| 8 | 0.039 / 0.129 | 0.084 | 95.9 / 96.4 mm |
| 9 | 0.281 / 0.390 | 0.336 | 100.9 / 105.0 mm |
| 10 | 0.290 / 0.462 | 0.376 | 100.6 / 103.1 mm |

Right-jaw mean delay fell from 635 to 237 ms between epochs 8 and 10. Both arms' position errors increased. Training playback also changed from 0.5× to 1× while optimization continued, so the improvement cannot be attributed to speed alone. The DiT and FoldNet++ tables use different evaluation protocols and are unsuitable for a direct model ranking. [1]

## What counts as a lift?
In 20 of the 48 validation demonstrations, the person closed both jaws and raised both fingertips at least 2 cm. I scored one prediction per positive demonstration. Both predicted jaws had to stay closed and both fingertips had to maintain the table-relative rise for at least 0.2 s. Epochs 8, 9 and 10 matched this criterion in 4, 9 and 10 of 20 cases. At epoch 11, 13 of 20 matched, including all ten matched at epoch 10. Left and right close F1 shifted to 0.364 and 0.390 (mean 0.377). The positive-only subset measures recovery of a demonstrated motion. It cannot detect false lifts on negatives, establish that cloth was held or measure the success of a physical pick. As of this evaluation none of these FoldNet++ checkpoints had a documented hardware trial. [1]

The physical video, offline timing panel and recorded trajectories support different conclusions. A useful next experiment would fix garment starting conditions, counterbalance checkpoints and score bilateral contact, sustained spread and release separately on every attempt. The public records contain documentation, selected recordings and results. Raw collections, training implementation and checkpoints are subject to the project's access terms. [1–3]

<!-- page -->

## References and experimental records

1. [Lee, J. H. Deployment census and held-out checkpoint evaluations, 6 December 2026.](https://github.com/physical-ai-robot-learning/egocentric-garment-manipulation/blob/main/docs/status_2026-12-06.md)

2. [Lee, J. H. Media ledger and 4 December bimanual spread.](https://github.com/physical-ai-robot-learning/egocentric-garment-manipulation/blob/main/media/README.md)

3. [Lee, J. H. World-frame calibration, synchronized sensing and Cartesian label generation.](https://github.com/physical-ai-robot-learning/egocentric-garment-manipulation/blob/main/docs/pipeline.md)

4. [BrikHMP18. HandUMI wearable parallel-jaw gripper. Hardware design.](https://github.com/murobotics-ai/handumi-hw)

5. [Lee, J. H. Physical replay and policy evaluation.](https://github.com/physical-ai-robot-learning/egocentric-garment-manipulation/blob/main/docs/results.md)

6. [Lee, J. H. Cross-camera probes and physical deployment observations, 18 November.](https://github.com/physical-ai-robot-learning/egocentric-garment-manipulation/blob/main/docs/status_2026-11-18.md)

7. [Chen, Y., Wei, Z., Xiao, B., Zhang, Z. and Wang, H. FoldNet++. CoRL, 2026.](https://pku-epic.github.io/FoldNetXX/)
