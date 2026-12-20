# Contact Timing and Bimanual Spreading in Garment Policies Learned from Wearable Demonstrations

Jeong Hwan Lee · Technical report · 20 December 2026

## Abstract

When a wrist camera fills with cloth at contact, the training target can disappear just as the robot needs to close its jaws. I instrumented two HandUMI grippers, calibrated a fixed RGB-D camera to two reBot arms, and recovered the demonstrated jaw-tip paths with CoTracker3, aligned depth, AprilTag anchors and wrist IMUs during tracking gaps. On identical withheld marker frames, interpolation and fusion errors were 102.5 and 15.9 mm on the left, and 111.7 and 18.9 mm on the right (frame-count-weighted demonstration medians). Physical replay exposed a second error: the jaws moved 107–115 ms later than their respective arms. In a selected rollout of a learned policy, measured jaw separation increased from 269 to 435 mm while the shirt's projected width increased from 141 to 251 pixels. The clip supports a local observation of spreading. In 215 archived deployments, the kinematic screen identified 125 candidates. Review of their recorded intervals confirmed bilateral acquisition and a retained spread of at least 100 mm for one second in nine distinct runs. In a separate offline intervention, altering the right hand's estimated contact probability left the other jaw's first closure unchanged across four scenes and five paired noise samples per scene. Transfer to held-out starting layouts remains untested.

**Keywords.** Bimanual manipulation · deformable objects · imitation learning · contact timing

## Introduction

A wearable gripper makes the human hand resemble the robot at the point of contact. It does not make the rest of the system equivalent. The arms have different kinematic constraints, the jaws move with different delays, and a camera attached to a robot wrist looks past a different gripper. In a deformable task a small difference in the first grasp changes what the second hand will encounter. Supervising the endpoints alone can therefore produce an accurate forecast of a demonstration and a poor action on the table.

![Two fixed-camera frames from one physical DiT deployment on 4 December 2026](figures/observations.jpg)

**Figure 1.** Two fixed-camera frames from one physical DiT deployment on 4 December 2026. The fabric moves with both jaws during the selected interval. Jaw separation increases from 269 to 435 mm in the robot telemetry. The clip ends before release. [1]

I built the measurement chain between the wearable jaws and the physical robot (Fig. 1). I first tested the reconstructed label against an external reference, then replayed a fixed two-arm plan to separate command conversion from tracking. Only after those checks could a wrist-image swap or a jaw-timing error be attributed to the policy interface. The paper follows that experimental order. BrikHMP18 designed the underlying HandUMI mechanism, while the instrumentation, metric reconstruction, control integration and contact experiments reported here are my work. [2, 3, 4, 5]

## From HandUMI demonstration to robot commands

I used two wearable parallel-jaw grippers to measure the motion that the robot would need to reproduce (Fig. 2). Each wrist camera recorded the cloth near its own jaw. In the marker-anchored configuration, a fixed Orbbec Gemini 336 RGB-D camera supplied the geometric reference for both hands. I calibrated that camera to the robot base, and separately measured the rigid offset from each gripper's marker rig to its jaw tip. Placing both hands on measured start marks made these transforms reusable across takes with the same camera placement. I recorded jaw aperture on the same host clock using the passive servo encoder in the encoder-equipped takes. The older video-derived jaw labels retain their own provenance. [6, 2, 3]

![HandUMI demonstration to physical commands in the marker-anchored garment pipeline](figures/handumi_pipeline.png)

**Figure 2.** HandUMI demonstration to physical commands in the marker-anchored garment pipeline. The earlier replay used marker and depth measurements with gap filling. For policy supervision I recovered a denser trajectory using CoTracker3, aligned depth, AprilTag anchors and wrist IMUs. Both routes express the jaw tip in the calibrated robot base. [3, 4, 7]

Let the transform with superscript B and subscript C map camera coordinates into the robot base. For one hand, C is the fixed camera, G the gripper rig and J the jaw-tip frame. Only the rig pose in the camera varies with the hand movement. The mapping for the other hand uses its own rig-to-tip calibration.

$$
{}^{B}T_{J}(t)={}^{B}T_C\,{}^{C}T_G(t)\,{}^{G}T_J.
$$

The two experiments share this coordinate convention. In the earlier marker-and-depth open-loop replay I moved targets smoothly away from the table and the midline, solved joint-limit-aware inverse kinematics (IK), and checked clearance before execution. Logging commanded and measured joints then made a planning error distinguishable from a tracking delay. For policy training I recovered the Cartesian path during marker occlusion, using the fusion method below. I kept this path before IK and paired it with the observed jaw state and camera frames. At deployment the policy predicts a short sequence from new images and robot state; online IK converts reachable tool poses to arm commands, while jaw commands are timed separately. This difference matters at contact: projecting the human target through IK and back moved it by about 58 mm at the 95th percentile of grasp frames. [3, 4, 8]

## Related work and experimental design

Portable demonstration systems such as UMI move data collection away from the robot by giving the human a gripper-like interface. Their treatment of relative actions and inference latency is particularly pertinent here. A relative trajectory can transfer the shape of a motion across embodiments, yet a constant table-height error need not appear in relative coordinates. A compensated trajectory can still miss contact when the arm and jaw execute with different delays. Both failure modes require an independent physical reference. [6, 4, 8]

FlingBot evaluates dynamic cloth unfolding by measuring how much cloth covers the work surface after manipulation. That outcome is measurable even if the fabric follows an unexpected path. Our filmed criterion is earlier in the sequence: a shirt may move with both hands and still settle with little coverage. A masked overhead image after release would connect the present contact study to that established endpoint. [9]

The wearable mechanism is BrikHMP18's HandUMI design. The contribution in this study is the instrumentation, calibration and integration of two such devices with a fixed camera and two physical arms, followed by the experiments that separate label quality from control performance. Diffusion Policy motivates receding-horizon action prediction. X-VLA supplies a contrasting cross-embodiment architecture, and FoldNet++ supplies weights trained for garment manipulation in simulation. The evaluations below do not place these models on a common leaderboard: the data, horizons and outcome definitions differ across experiments. [2, 10, 11, 12]

**Table I. Questions and units of analysis.** Questions, independent observations and units of analysis.

| Question | Observation | Unit |
| --- | --- | --- |
| Does the rig locate a jaw tip? | Held-out camera or pivot residual | Calibration pose |
| Is an action geometrically reproducible? | Human, command and encoder-FK traces | Replay window |
| Does a policy predict contact timing? | Predicted and demonstrated closures | Eligible held-out observation |
| Does cloth follow both jaws? | Paired fixed view and telemetry | Continuous physical interval |

The physical criterion is stricter than observing simultaneous jaw closure (Table I). A closed jaw can be empty. The filmed criterion requires a visible shirt edge or region to continue moving with each jaw while the inter-jaw distance grows. It does not require a flat shirt at the end. This distinction permits affirmative evidence about spreading while leaving whole-task reliability open. [1, 13]

## Metric calibration and pose observability

The person begins with each gripper at a measured start pose (Fig. 3). The fixed RGB-D camera is calibrated to the robot base, so table markers allow the transform to be re-established after a camera move. The wrist cameras provide policy observations and the IMUs provide orientation information. A passive jaw encoder supplies aperture. The timestamp at image exposure, rather than the time at which a processed frame arrives, provides the state reference. [3, 8]

![The two wearable acquisition devices](figures/rig.jpg)

**Figure 3.** The two wearable acquisition devices. Their cameras and jaw encoders record local observations and opening. The fixed depth view relates both hands to the calibrated work surface. The underlying HandUMI hardware is credited to its designer. [2, 3]

**Table II. Independent calibration checks.** Complementary calibration checks. The residuals refer to different measurements and cannot be summed as independent errors. [4]

| Quantity | Observed discrepancy | Independent reference |
| --- | --- | --- |
| Fixed camera to base | 0.98 px held-out reprojection | Five-fold held-out poses |
| Marker rig to jaw tip | 5–7 mm RMS | Independent pivot test |
| Absolute robot jaw at home | 6–9 mm | Physical tape measurement |
| Human-to-robot tool orientation | 2–9° spread | Tool-axis calibration |

A forward-kinematics comparison made with the same incorrect robot model on both sides can be internally consistent (Table II). Tape and camera checks identified a modeled fingertip displacement of 89 mm, an arm-mount offset of 70 mm and approximately 3°, and a left second-joint zero correction of −8.4°. The held-out camera residual measures calibration quality after fitting. The tape check tests a different quantity, namely where the robot's jaw actually is. This separation was essential before interpreting centimeter-scale policy errors. [3, 4]

## Recovering contact-centered action labels

At a grasp, the wrist view can become almost entirely fabric. Wrist-camera SLAM achieved errors of 2–14 mm on held-out marker frames where it tracked, yet recovered only 19–48% of all frames and 0–38% of marker-hidden frames around grasps. Joining restarted segments introduced jumps of 40–73 mm. Reporting accuracy only on successful track fragments would omit precisely the intervals on which jaw timing depends. Monocular-inertial scale was also poorly constrained in these recordings: median hand accelerations of 0.07–0.16 m/s² were below measured accelerometer biases of 0.25–0.43 m/s². [4]

I ran CoTracker3 on points attached to each gripper in the fixed RGB image. Aligned depth lifted these image tracks to metric 3-D points. Fitting the known rigid gripper geometry located the jaw tip even when the point tracks remained visible but the AprilTags did not. Visible AprilTag poses supplied absolute anchors; the fit included a constant bias correction. I restricted the wrist IMU acceleration term to gaps in the visual tracks. A hidden AprilTag alone therefore did not trigger inertial filling. This was the configuration recorded as Cg. It used the external camera to keep following the gripper while cloth filled the wrist view. [14, 3, 7]

Fig. 4 shows a recorded example of the three source conditions. To test accuracy on independent takes, I withheld AprilTags that had actually been visible, predicted their positions without those observations, and compared the estimates with the withheld reference. The retrospective audit matched both estimators to the same physical hand, demonstration, mask and reference timestamp. The reference is the reconstructed gripper point observed by the marker rig. This trace does not directly measure contact between a fingertip and the garment. The tag-free configuration shown in Fig. 6 used taped start positions, depth and the resting IMU heading and was evaluated separately. [4, 7, 8]

The held-out panel contains 30 demonstrations across two takes. In each of three offsets, every third four-second block of tag observations was hidden; scoring required at least two reference tags and used each eligible hand-frame in its corresponding hidden offset. Linear interpolation used the unhidden tag measurements and clamped to the nearest knot at the ends. Re-interpolating the visible knots recovered the archived baseline. For 18 hand-demonstration windows, the 50 ms time grid allowed two end boundaries; the original saved frame count fixed the boundary. All available recalculated fusion medians agreed with the archived values within 0.000001 mm. The fused estimate came from the corresponding masked CoTracker3, depth, tag and IMU trajectory. Both were evaluated against the same 3-D point by Euclidean distance in millimeters. [15]

Within each hand, take and demonstration, the summary statistic is the median frame error. Averaging these medians with weights equal to their eligible frame counts gave interpolation versus fusion of 102.49 versus 15.89 mm on the left (5,791 hand-frames) and 111.67 versus 18.86 mm on the right (1,171). Pooling frames before taking a median gave 97.31 versus 15.62 mm and 106.06 versus 18.11 mm, respectively. The earlier approximately 42 mm interpolation figure could not be reproduced on this held-out panel. Fig. 5 shows the paired demonstration-level errors. In the most severe right-hand reversal, three eligible frames gave a 340.75 mm median for fusion and 162.46 mm for interpolation. The two arms have different numbers of visible reference frames; consecutive measurements within a take are correlated. [15]

![Recorded jaw-tip reconstruction during the first of three 1 November sleeve-pinching demonstrations (5](figures/pinch_reconstruction.jpg)

**Figure 4.** Recorded jaw-tip reconstruction during the first of three 1 November sleeve-pinching demonstrations (5.8 s on the source clock). Left: paths projected into the fixed camera. Right: the same paths in the robot base. Green marks visible AprilTag anchors with visual tracking, blue marks CoTracker3 with depth while tags are hidden, and orange denotes IMU use in a visual tracking gap in the recording's legend. The left hand pinches while the right remains at its start position. [16, 7]

![Each line connects the two median 3-D errors for the same demonstration and physical hand](figures/masked_marker_pairs.png)

**Figure 5.** Each line connects the two median 3-D errors for the same demonstration and physical hand. Fusion had lower error in all 30 left-hand comparisons and 22 of 26 right-hand comparisons with a reference. Colors identify the two recording takes. [15]

![A tag-free demonstration reconstructed in the fixed view with wrist observations alongside](figures/tracking.jpg)

**Figure 6.** A tag-free demonstration reconstructed in the fixed view with wrist observations alongside. The example illustrates the coordinate convention and the contact-centered views. It is a human demonstration. [8]

For the first 139 flattening demonstrations, 133 were graded GOLD, five SILVER and one rejected. GOLD required at least 95% tracking, bounded gap duration and no gap at a grasp. Labels were stored before inverse kinematics: on approximately 123,000 arm-frames, converting through IK and back to Cartesian coordinates displaced the target by about 53 mm at the 95th percentile, rising to about 58 mm at grasps. A joint-feasible projection is useful to execute, but using it as supervision would silently redefine the human target. [4]

## Replay as a controlled intervention

The replay test separates three paths in the same robot frame (Fig. 7). Let A be the reference human or robotized jaw-tip path, B the forward kinematics of commanded joints, and C the forward kinematics of measured joints. B minus A describes planning and conversion error. C minus B describes tracking error. The analysis aligned C to B by selecting a lag in the interval 0–1.5 s. Relative displacement metrics remove constant offsets, so absolute checks from the calibration study remain necessary. The terms are vector discrepancies. Their scalar RMSE values are not additive. [4]

![Matched human demonstration and robot replay](figures/replay.jpg)

**Figure 7.** Matched human demonstration and robot replay. Comparing both views at the demonstrated time permits localization of jaw closure relative to the cloth and table, independently of the robot's execution speed. [4]

**Table III. Measured two-arm trajectory replay.** Full two-arm replay of a 33 s demonstration, executed in about 94 s. Distances in mm are relative to the robotized path used for replay. [4]

| Arm | Position RMSE | Position p95 | Tracking C−B | Planning B−A |
| --- | --- | --- | --- | --- |
| Right | 17.2–17.4 | 35–37 | 12.1–12.3 | 8.6 |
| Left | 29.0–30.3 | 50–51 | 14.5–15.5 | 22.6 |

Writing the discrepancy at an aligned sample makes the possible cancellation explicit. With the same coordinate frame and timestamps, the following identity holds pointwise.

$$
C(t)-A(t)=[C(t)-B(t)]+[B(t)-A(t)].
$$

Single-arm translation strokes passed 16 of 18 parity checks. Two free-motion tests had RMSEs of 13.7 and 14.6 mm. Repeating the same two-arm plan yielded trajectories agreeing within approximately 1 mm, even though the left arm consistently deviated more from its target (Table III). Across two replays with the shirt initially 15–20 cm farther away, the jaws closed on the table. A separate replay caught and dragged an edge. The repeatability experiment establishes a stable apparatus for diagnosing error, while the moved-shirt condition establishes the need for visual feedback. [4]

### Measuring the difference between moving and closing

On the physical robot I sent small frequency sweeps through the arm and jaw command channels and cross-correlated the commands with measured motion. Left and right arm delays were 58 and 64 ms. The corresponding jaws took 173 and 171 ms. Thus a command timestamp shared by an arm and its jaw implied different physical event times (Fig. 8). Advancing the jaw command relative to its own arm by their measured difference gives 115 ms on the left and 107 ms on the right. The original implementation scheduled the channels individually. At a grasp, a jaw with the correct closing pose could otherwise close only after the arm had already passed it. [8]

![Measured command-to-motion delays on the physical arms](figures/delay.png)

**Figure 8.** Measured command-to-motion delays on the physical arms. The paired markers compare the arm and jaw on the same side. The horizontal differences are derived from the recorded chirp measurements. [8]

Camera delay required a separate reference. I filmed the host clock and measured 1.4 ms for the fixed view, 38 ms for the left wrist and 61 ms for the right wrist. Accordingly, state alignment used the fixed image’s exposure time. Simply advancing the arm action by a single inference latency would not correct these side-specific jaw and image offsets. There is no matched trial series isolating the effect of compensation on cloth retention. The experiment supports a timing correction with measured sign and magnitude. [8]

### Testing the observation when the jaws are empty

A useful negative control was available without moving the arm: close a robot jaw with no cloth between the fingers. A classifier trained on the human grippers assigned held probabilities of 0.97 and 0.94 to these empty closed robot jaws. The robot fingers appeared larger and glossier in the recorded views. In deployment I used jaw state as the available closure signal while retaining video as the independent check for cloth. A jaw-state bit establishes that the mechanism closed. It cannot by itself label a retained object. This is why the physical spreading example combines fixed-view motion and telemetry. [8, 1]

## Policy training and deployment discrepancies

A reduced sleeve-pinching task supplied an interpretable contact test. A DiT trained on 197 pinching demonstrations grasped and pulled the left sleeve on 2 November. On a subsequent bilateral policy, a filmed 7 November interval showed edges held apart before the shirt bunched again later in the run. Those physical trials were unscored. The contrast between the two clips matters: acquiring one edge tests a different feedback sequence from retaining two edges and placing the cloth flat. [17, 1]

**Table IV. Policy and deployment interventions.** Diagnoses that changed the policy or deployment interface. [8, 5, 18]

| Intervention | Measured observation | Consequence |
| --- | --- | --- |
| Separate arm/jaw timing | Motion delays 58–64 vs 171–173 ms | Schedule each command channel independently |
| Swap vs grey wrist views | X-VLA changed 0–1 vs 18–62 mm | Probe hand identity separately from image use |
| Correct deployment image history | Earlier runner supplied previous and current high-resolution wrist features | Match training-time inputs before timing inference |
| Compare inference implementations | 101 ms with Core ML and 0.3–0.6 mm position difference on three fixed-noise frames | Check parity independently of controller performance |

A wrist-image swap preserves texture and the presence of grippers while changing which view is associated with which arm (Table IV). Greying removes both identity and image evidence. The small swap effect in one X-VLA checkpoint, together with the larger grey-image effect and the observed arm confusion, is consistent with weak hand binding on those inputs. It does not identify which internal representation caused the error. A follow-up policy explicitly associated wrist features with their own arm. [5, 19]

The November deployment audit also found a mismatch in high-resolution image history. Correcting it reduced Python inference time before the later inference-engine change. The 101 ms measurement and same-noise numerical comparison were made separately from physical task trials. They establish a computational option for faster replanning, without attributing improved grasping to that option. [18]

### Distinguishing image use from arm identity

The three held-out images in the wrist-swap test make its interpretation concrete. On the same three contexts, interchanging the wrists changed the X-VLA motion forecast by 0, 1 and 0 mm. Replacing both images by a constant grey field changed it by 62, 47 and 18 mm. The grey perturbation establishes sensitivity to image content. The swap probes whether the association between wrist and arm is used at those anchors. I chose these two interventions after a physical run in which the left arm rose approximately 18 cm and crossed toward the side usually reached by the demonstrator’s right hand. [5]

A separate wrist-primary policy permitted a complementary test: remove the fixed-camera image and measure the change in held-out wrist-conditioned prediction. Validation error changed from 48.7 to 48.8 mm. That small difference constrains the influence of the fixed view on that model and validation set. It does not show that the fixed depth view was dispensable for collecting accurate action labels in the first place. The same camera can be important to supervision and have little effect as a policy input. [19, 3]

### Returning an offline diagnosis to the table

The wrist-swap probe suggested an architectural change, but the robot also had a geometric fault that a network change could not explain. Jaw-tip touches measured the robot table 24.8 mm higher on the left and 22.2 mm higher on the right than the table height used in the data frame. The left arm gave inconsistent heights across eleven contact points. I corrected its shoulder-pitch offset by 4.36°, reducing the standard deviation across points from 10.5 to 3.8 mm. This test used the physical work surface as a reference independently of the policy. It explains why a seemingly sensible forecast could still drive the jaw into the table. [19]

I also tested a repaired X-VLA variant with distinct embeddings for the two wrist views (Table V). Replacing only the left or right wrist image with another demonstration’s view raised moving-anchor validation error from 81.0 mm to 96.0 or 99.5 mm, mainly on the corresponding arm. Greying both raised it to 109.0 mm. The unilateral perturbation provides stronger evidence of arm-specific image use than sensitivity to greying alone. The test still leaves the causal contribution to physical cloth retention open. [19]

**Table V. Matched moving-anchor validation.** Matched November validation on 42 human demonstrations, sampled every 64 frames (574 anchors before conditioning). Error is mean jaw-tip position error over the 32-row chunk on moving anchors with over 30 mm displacement. The five-step DiT setting matches deployment. [19]

| Predictor on the same anchors | Moving-anchor error |
| --- | --- |
| Hold the observed pose | 123.6 mm |
| 34-D DiT with spatial attention | 75.8 mm |
| X-VLA with separate wrist embeddings | 81.0 mm |
| Public folding initialization, two fine-tuned checkpoints | 86.5 / 87.0 mm |

The repaired model answers the identity question, while the different model scores in the matched comparison address forecast accuracy. Both use the November 0.7× data. The December comparison uses different checkpoints, horizons and data selection. Treating the later table as a repeat of the earlier one would introduce a change of population at the same time as the change of architecture. [19, 13]

## Physical deployment and DiT checkpoint selection

For the late-November/December corpus, a deployment required a unique run ID with video, summary and transmitted commands. Reconciliation across the robot and its archive found 3 runs on 29 November, 36 on 30 November, 34 on 2 December, 57 on 3 December and 85 on 4 December. Two human-trajectory replays and older summaries without the dedicated transmission record are outside this denominator. Operator stops and variable initial cloth configurations preclude a common success rate. [13]

**Table VI. DiT checkpoint comparison.** Two checkpoints evaluated on identical 1,882 starting frames from 48 held-out demonstrations. Five DDIM steps and a jaw threshold of 0.40 were held fixed. [13]

| Epoch | Training step | Jaw-close F1 | Mean TCP error |
| --- | --- | --- | --- |
| 47 | 41,595 | 0.490 | 44.26 mm |
| 55 | 48,675 | 0.467 | 43.62 mm |

Moving to epoch 55 reduced trajectory error by 0.64 mm and reduced close-event F1 by 0.023 (Table VI). The two criteria select different checkpoints. Start frames are nested within demonstrations, so the large frame count does not translate into 1,882 independent instances of garment behavior. No paired uncertainty analysis at the demonstration level is available for the small error difference. [13]

The 85 runs on the final date account for 39.5% of the census. Within that date, 73 runs used the eight-GPU DiT family, ten a mixed-data DiT, and two WP406. These are deployment exposures. A family with more recorded executions has more opportunities to yield a visually clear segment even if its per-attempt performance is identical. Checkpoint selection from this video and checkpoint selection from the held-out table must therefore be interpreted separately. [13, 1]

The epoch-55 run recorded at 17:53:32 on 4 December supplies the selected interval. Frames 33–58 cover original UI playback at 3.30–5.90 s and deployment-log time at approximately 19.73–34.53 s. The public 3.92 s clip was exported against camera exposure times at four times real speed. Both sides of the blue shirt move with the jaws as the measured TCP separation grows from roughly 269 to 435 mm. The 166 mm increase is inter-tip separation, not an estimate of cloth strain or flattened area. The public edit begins after acquisition and ends before release; the complete archived recording includes the approach. [15] [1]

### Retrospective adjudication of bilateral acquisition and retention

The recorded archive contained 21,183 saved image frames across the 215 runs. To screen for a possible spread, the audit reconstructed both gripper positions from measured joint angles within the synchronized observation interval. It tested whether separation could remain at least 100 mm above an earlier separation for one second, before requiring contact evidence. The screen retained 125 runs (Table VII). A further 82 had no qualifying measured interval and eight contained only one saved frame. A qualifying separation can also occur with two empty jaws. [15]

**Table VII. Eligibility for visual spread assessment.** All transmitted physical runs screened within their recorded intervals. The candidate column counts kinematic eligibility before inspection of cloth contact. Single-frame recordings cannot establish duration. [15]

| Date | Runs | Candidates | Below criterion | Single frame |
| --- | --- | --- | --- | --- |
| Nov 29 | 3 | 0 | 0 | 3 |
| Nov 30 | 36 | 18 | 16 | 2 |
| Dec 2 | 34 | 13 | 19 | 2 |
| Dec 3 | 57 | 39 | 18 | 0 |
| Dec 4 | 85 | 55 | 29 | 1 |
| Total | 215 | 125 | 82 | 8 |

For a positive observation, the recording must show a free garment, each gripper acquiring fabric, and fabric following both jaws during the subsequent spread. The measured gain is relative to a conservative frame showing both contacts. Duration comes from synchronized measurements and the high-rate joint log. Cropped or occluded contact, ambiguous acquisition, operator intervention and unobserved intervals restrict what can be scored. Selection for detailed review and the actual interval between camera exposures are tracked in the released ledger. [15]

All 125 kinematic candidates received synchronized global and bilateral wrist-image review of selected windows. Twelve initially selected recordings yielded seven visible bilateral acquisitions followed by the verified spread. In the other 113 candidates, 2,309 of 14,446 saved frame times were inspected; all frames were covered in 18 runs. Two further runs met the same endpoint. In 95 the inspected attempt did not meet it, and in 16 the evidence was indeterminate. In the first 12, three additional clips showed the cloth following both jaws with uncertain acquisition timing or regrasp, and two showed a missing or lost contact in the inspected window. An unsuccessful interval does not classify later attempts in the same run. [15]

Nine recordings met the endpoint across seven of 24 logged DiT steps. One was recorded on 3 December (R103, 162.56 mm for 1.725 s), and eight on 4 December. At two step labels the event recurred in separate recordings on 4 December. Step 038055 had 16 archived runs, of which 11 passed the kinematic screen. Both confirmed holds at this step had camera gaps below one second. Step 027200 had eight runs, all kinematically eligible. Its two confirmed holds had sparser images. R153 required reacquisition and R156 released the cloth immediately after the scored hold. Across the archive, four of nine confirmed recordings retained support under a maximum one-second camera-gap criterion. The logs identify the training step but do not specify a photographed starting layout or its training-set membership. Window selection was retrospective and unblinded. [15]

**Table VIII. Repeated physical observations at the same training step.** Gain is the minimum increase in jaw separation during the verified hold. Gap is the longest interval between saved fixed-camera exposures during that hold. [15]

| Step | Run | Gain (mm) | Hold (s) | Gap (s) |
|---|---|---:|---:|---:|
| 038055 | R153 | 122.11 | 8.415 | 0.535 |
| 038055 | R156 | 103.73 | 3.381 | 0.868 |
| 027200 | R182 | 106.62 | 6.373 | 1.603 |
| 027200 | R183 | 120.29 | 3.288 | 2.168 |

The primary filmed example is R211 in the anonymized ledger. After both contacts were visible, its measured gain remained at least 108.68 mm for 4.665 s over 88 high-rate samples. The largest gap between saved images during this hold was 0.667 s. This evidence extends the published crop by including the archived approach. Camera evidence of retention is limited to the recorded exposures; high-rate telemetry verifies separation between them. [15, 1]

### Measuring the shirt separately from the jaws

Jaw separation can grow while the grippers are empty. I therefore measured a second observable in the released fixed-camera crop: the horizontal span of the blue shirt in the image (Fig. 9). For each decoded 520 by 224 RGB frame, I retained pixels with a blue value of at least 36 and blue at least 20 digital levels above both red and green. I took the difference between the nearest-rank 95th and 5th percentiles of their horizontal coordinates. Using interior quantiles limits the influence of isolated colored pixels. The script reads the public MP4 directly and can export every frame's bounds as a CSV. [20, 1]

![Projected shirt width in one selected physical spread](figures/projected_spread.png)

**Figure 9.** Projected shirt width in one selected physical spread. Vertical lines mark the central 90% horizontal bounds of the selected pixels. In panel C the solid curve uses a blue excess of 20 digital levels; the upper dashed and lower dotted curves use 12 and 28. The horizontal axis counts exported frames in playback order. [1, 20]

Across the 94 exported frames, the central width rose from 141 to 251 pixels, peaked at 273 and then narrowed before the clip ended. Thresholds of 12 and 28 gave endpoints of 144 to 254 and 137 to 247 pixels, respectively. Thus the net change was 110 pixels at all three cutoffs. The independent jaw telemetry rose by 166 mm over the selected interval. Perspective, rotation and folds affect the image width, so it measures apparent lateral spread in this fixed view. Re-encoded frames all belong to the same selected sequence. A test of retention across starts would need separate attempts recorded from acquisition through release. [1, 20]

## FoldNet++ adaptation and event-conditioned validation

The six-embodiment pretrained FoldNet++ weights were adapted to fixed and wrist views using two RTX 4090 GPUs. Data preparation identified 916 full demonstrations and 282 entries providing partial grasp supervision. The native-speed panel contains seven held-out recordings, 48 demonstrations and 291 observations, of which 189 qualify for timing. A 32-step forecast at 20 Hz spans 1.6 s. Closures within ±100 ms match the demonstrated event. F1 is computed separately for each jaw. [12, 13]

**Table IX. Jaw timing and fingertip error.** Event timing and position on the native-speed panel. Left/right TCP errors are means in mm. The available comparison of position spans epochs 8–10. [13]

| Epoch | F1 left | F1 right | Mean F1 | TCP left / right |
| --- | --- | --- | --- | --- |
| 8 | 0.039 | 0.129 | 0.084 | 95.9 / 96.4 |
| 9 | 0.281 | 0.390 | 0.336 | 100.9 / 105.0 |
| 10 | 0.290 | 0.462 | 0.376 | 100.6 / 103.1 |
| 11 | 0.364 | 0.390 | 0.377 | — |

![Bilateral lift-motion agreement on 20 demonstrations selected for positive ground-truth motion](figures/evaluation.png)

**Figure 10.** Bilateral lift-motion agreement on 20 demonstrations selected for positive ground-truth motion. Both predicted jaws must stay closed and both fingertips must sustain at least 2 cm of rise above their reference height for 0.2 s. [13]

Between epochs 8 and 10, the right jaw's mean closure delay dropped from 635 to 237 ms while the mean left and right position errors rose by 4.7 and 6.7 mm (Table IX). Between epochs 10 and 11, mean F1 scarcely changed, although the two jaws moved in opposite directions and the number of sustained-rise matches increased from 10 to 13. All ten earlier matches were retained (Fig. 10). The timing average can therefore conceal both arm-specific change and a change in bimanual sequence agreement. Playback speed and training duration changed together, precluding attribution to either alone. [13]

## Does contact evidence change the next command?

### Intervening on a single contact estimate

A gripper can close on empty space, and a second grasp can fail even when the first hand visibly holds cloth. I asked whether a stronger estimate of support changes the predicted timing of the reaching hand. This is an intervention on a learned signal. A physical change of camera pose would alter many visual features at once.

At Joint11 epoch 6, I selected four recorded examples for each supporting hand. For every example and each of five diffusion seeds, I replayed the same images, proprioception and initial noise under three conditions. I kept the network's own contact estimate or set the supporting hand's contact probability to 0.01 or 0.99 before downstream conditioning. The other hand's estimate remained unchanged. I compared the first predicted closure step across the low and high conditions, treating no closure as a distinct outcome.

With the right hand supporting the shirt, the mean probability of the two-hand phase was 56.1% at the low setting, 60.2% without intervention and 62.4% at the high setting. The predicted left-hand path shifted by 2.42 mm on average between interventions, measured as mean Euclidean displacement over steps and paired predictions. The first closure was identical in all 20 pairs, including nine in which the jaw never closed. With the roles reversed, the mean displacement was 5.40 mm and the right jaw changed its first closure in three pairs. The aggregate counts passing the command test below were unchanged in both directions, at 1/20 and 15/20 respectively. The pairing reveals a change in timing that counts alone would conceal.

### Separating direction, timing and support

I next screened 48 validation demonstrations from seven recording groups independently of policy outputs. I counted each combination of supporting hand and demonstrated closure event once and checked the fixed and wrist views for visible support. Of 170 left-hold candidates, 14 had an empty supporting jaw, 62 were uncertain, four provided only 24 steps and one failed trajectory checks. Of 52 right-hold candidates, 29 were empty, 18 were uncertain and one provided only 24 steps. The resulting 89 left-hold and four right-hold windows came from 40 and four episodes, respectively. Multiple windows can share the same episode. Recovery recordings used for training were excluded.

I scored a 32-step forecast at 20 Hz. A normalized opening at or below 0.30 counted as closed. The supporting jaw had to remain closed, and the reaching jaw had to close within four steps of the demonstrated first closure and remain closed thereafter. An inaccurate approach can pass this timing test. I therefore measured the reaching tip's 3-D error separately at the demonstrated closure step.

The follow-up policy, Joint13, used a history of visual and gripper observations to predict which hand should keep holding. Auxiliary losses supervised the reaching trajectory and closure. Training continued from Joint12 epoch 9. The comparison uses the archived epoch 8 baseline. These checkpoints differ in training exposure as well as model design.

**Table X. Command predictions on recorded demonstrations.** Counts and their equally weighted mean use seed 17231. The final column averages the directional rates across seeds 17231 through 17235 on the same windows.

| Checkpoint | Left holds | Right holds | Equal weight | Five seeds |
|---|---:|---:|---:|---:|
| Joint12 epoch 8 | 48/89 | 0/4 | 27.0% | 36.5% |
| Joint13 epoch 2 | 48/89 | 0/4 | 27.0% | 30.5% |
| Joint13 epoch 4 | 54/89 | 0/4 | 30.3% | 39.3% |
| Joint13 epoch 6 | 61/89 | 0/4 | 34.3% | 37.4% |

### Sensitivity to sampling and to the holding side

In Table X, I averaged the two directional pass rates with equal weight. Each right-hold window therefore contributes 12.5 percentage points to the single-seed score. Joint13 epoch 6 led at the fixed seed, whereas epoch 4 scored higher across five seeds. The same four right-hold scenes recur under all five seeds. Differences could also reflect recording conditions, so the observed asymmetry cannot establish an intrinsic left-arm deficit.

At epoch 4, the model correctly identified the right hand's role in all four windows. It maintained that jaw's closure in two and closed the left jaw on time in one. None met the full criterion. Median left-tip error at reference closure was 92.1 mm. In this setting an informative next observation would need to affect the approach or the timing of closure to improve the grasp. A paired physical comparison with and without that observation remains open. [Screening, counts and scoring code](evidence/contact/README.md)

## Discussion

The results identify two different paths from good tracking to poor contact. The first occurs before training. Marker visibility is selective, kinematic projection can move an apparently valid target by several centimeters, and a repeatable arm can reproduce the wrong contact point. The second occurs in the learned feedback loop. A model can respond to wrist images without preserving hand identity, or reduce average position error while closing less accurately. These mechanisms are supported by different tests and call for different interventions. Recalibrating a rig would not resolve hand confusion. Changing a network would not repair an incorrect table frame. [4, 5, 13]

### Scope of inference

The full-chain physical evidence comes from one setup and one demonstrator. The archive screen and image review establish which observations support acquisition and retained spreading. Variation in starts and checkpoint selection limits inference across policies. Final flatness, release success and completed folds were not systematically scored. The FoldNet++ sustained-rise panel was selected on positive human motion. It does not identify false positives when the person did not lift, nor can a predicted closed jaw prove fabric retention. The DiT and FoldNet++ tables use different horizons and populations. Their absolute errors should not be interpreted as a head-to-head comparison. [13, 1]

### A discriminating next experiment

The decisive comparison is between two matched training conditions: linear interpolation of available marker positions and the fused trajectory labels. Train both from the same human episodes using common valid time windows, unchanged images, jaw labels, backbone, initialization, compute budget and checkpoint-selection rule. Holding the windows fixed tests label quality; a second comparison allowing the extra recovered frames would test coverage. Keep camera placement and arm/jaw timing fixed for both controllers.

For a future physical test, photograph and recreate each starting cloth layout, randomize the order of the two policies within the pair, and record every attempt from before the first command through release or stop. A proposed primary outcome is visible bilateral acquisition followed by a 100 mm increase in jaw separation with fabric retained at both jaws for one second. A missed acquisition is a failure of that endpoint. Record release, post-release flatness, stops and visually indeterminate trials separately. A reviewer blinded to policy identity could score the fixed-view clips alongside synchronized jaw telemetry. Report the four paired outcomes (both, fused only, interpolation only, neither) and the indeterminate pairs. The difference between the two discordant counts divided by the number of scorable pairs estimates the paired difference on those layouts. For a first-attempt pilot, the accompanying protocol balances policy order within each photographed layout and releases a blinded scoring sheet. The reference translation and orientation, reserved placements, and both weight digests must be frozen before deployment. There are no completed paired trials in this study. [Pilot protocol and scorer](evidence/paired_layouts.md)

## Conclusion

Calibrated wearable demonstrations supported physical bimanual spreading and exposed measurable differences between positional, temporal and contact criteria. The strongest checkpoint under one criterion need not be the strongest under another. Nine archived runs support a bilateral acquisition followed by retained spreading. A randomized layout-matched comparison is still needed to estimate the effect of the reconstructed training labels on that outcome.

## Data and code availability

The width measurement can be rerun on the released video with Python and FFmpeg. The release includes masked-marker summaries, a deployment ledger and the aggregate command counts with a scoring script. The source recordings and full 3-D trajectories remain in the experiment archive. [15] Calibration procedures, dated evaluation tables and the LaTeX manuscript accompany the video. [20, 4] Access to the training implementation may be requested through the repository. [1, 3, 13]

## References

1. [J. H. Lee, “Bimanual spread on 4 December and recording coordinates,” project record, 2026.](https://github.com/physical-ai-robot-learning/egocentric-garment-manipulation/blob/main/media/README.md#bimanual-spread-on-4-december-2026)

2. [BrikHMP18, “HandUMI,” open-source hand-worn parallel-jaw gripper design, murobotics-ai.](https://github.com/murobotics-ai/handumi-hw)

3. [J. H. Lee, “World frame, sensor synchronization and jaw-tip reconstruction,” project record, 2026.](https://github.com/physical-ai-robot-learning/egocentric-garment-manipulation/blob/main/docs/pipeline.md)

4. [J. H. Lee, “Garment trajectory replay and policy results,” project record, 2026.](https://github.com/physical-ai-robot-learning/egocentric-garment-manipulation/blob/main/docs/results.md)

5. [J. H. Lee, “Wrist-view probes and physical deployment observations,” project record, 2026.](https://github.com/physical-ai-robot-learning/egocentric-garment-manipulation/blob/main/docs/status_2026-11-18.md)

6. [C. Chi et al., “Universal Manipulation Interface: In-the-Wild Robot Teaching Without In-the-Wild Robots,” Robotics: Science and Systems, 2024.](https://umi-gripper.github.io/)

7. [J. H. Lee, “Trajectory-source comparison and implementation history,” project record, 2026.](https://github.com/physical-ai-robot-learning/egocentric-garment-manipulation/blob/main/docs/history.md)

8. [J. H. Lee, “Garment deployment and timing adjustments, 12 November,” project record, 2026.](https://github.com/physical-ai-robot-learning/egocentric-garment-manipulation/blob/main/docs/status_2026-11-12.md)

9. [H. Ha and S. Song, “FlingBot: The Unreasonable Effectiveness of Dynamic Manipulation for Cloth Unfolding,” CoRL 2021, PMLR 164, 2022.](https://flingbot.cs.columbia.edu/)

10. [C. Chi et al., “Diffusion Policy: Visuomotor Policy Learning via Action Diffusion,” Robotics: Science and Systems, 2023.](https://diffusion-policy.cs.columbia.edu/)

11. [J. Zheng et al., “X-VLA: Soft-Prompted Transformer as Scalable Cross-Embodiment Vision-Language-Action Model,” arXiv:2510.10274, 2025.](https://arxiv.org/abs/2510.10274)

12. [Y. Chen, Z. Wei, B. Xiao, Z. Zhang and H. Wang, “FoldNet++: A Large-Scale Synthetic Dataset for Robotic T-Shirt Folding and Unfolding,” Conference on Robot Learning, 2026.](https://pku-epic.github.io/FoldNetXX/)

13. [J. H. Lee, “Garment deployment census and native-speed checkpoint evaluations,” project record, 2026.](https://github.com/physical-ai-robot-learning/egocentric-garment-manipulation/blob/main/docs/status_2026-12-06.md)

14. [N. Karaev et al., “CoTracker3: Simpler and Better Point Tracking by Pseudo-Labelling Real Videos,” arXiv:2410.11831, 2024.](https://arxiv.org/abs/2410.11831)

15. [J. H. Lee, “Archived physical outcomes and matched hidden-marker measurements,” project record, 2026.](https://github.com/physical-ai-robot-learning/egocentric-garment-manipulation/blob/main/report/evidence/README.md)

16. [J. H. Lee, “Source-coloured jaw-tip reconstruction from three filmed pinching demonstrations,” project record, 2026.](https://github.com/physical-ai-robot-learning/egocentric-garment-manipulation/blob/main/media/pinching_cg_gold_trajectory_sources.mp4)

17. [J. H. Lee, “Garment policy development and recorded bilateral execution on 7 November,” project record, 2026.](https://github.com/physical-ai-robot-learning/egocentric-garment-manipulation/blob/main/docs/status_2026-11-07.md)

18. [J. H. Lee, “Rebuilt collection and corrected deployment input,” project record, 2026.](https://github.com/physical-ai-robot-learning/egocentric-garment-manipulation/blob/main/docs/status_2026-11-28.md)

19. [J. H. Lee, “Table height, state representation and wrist identity tests,” project record, 2026.](https://github.com/physical-ai-robot-learning/egocentric-garment-manipulation/blob/main/docs/status_2026-11-23.md)

20. [J. H. Lee, “Pixel-width analysis of the released dual-arm spread clip,” project record, 2026.](https://github.com/physical-ai-robot-learning/egocentric-garment-manipulation/blob/main/report/measure_spread.py)
