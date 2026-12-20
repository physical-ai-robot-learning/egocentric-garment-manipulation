# Does a contact estimate change the next grasp?

**20 December 2026 · Offline intervention and validation on wearable demonstrations**

A closed gripper can be empty. When one hand already holds the shirt, a second failure is possible. The policy can recognize the supporting hand and still let go too early or mistime the other jaw. I tested how changing a single contact estimate affected the commands, then checked later policies on a larger set of recordings in which one hand held the cloth while the other reached.

## 1. Change the contact estimate and replay the same observation

For each holding side I used four recorded examples with five diffusion seeds per example. At Joint11 epoch 6 I replaced the predicted probability of cloth in the supporting jaw with 0.01 or 0.99 before it entered the policy. I also ran the unmodified model. I held images, robot state, measured jaw openings and sampling noise fixed within each comparison. The opposite hand's contact estimate was unchanged.

| Holding hand | Change in first closure of the free jaw, low vs high | Mean shift of free-hand path | Passes at 0.01 | Unmodified | Passes at 0.99 |
|---|---:|---:|---:|---:|---:|
| Right | 0/20 | 2.42 mm | 1/20 | 1/20 | 1/20 |
| Left | 3/20 | 5.40 mm | 15/20 | 15/20 | 15/20 |

A change counts a different first closure step, including a switch between closing and never closing. The path shift averages the 3-D distance between the two predictions over steps and paired samples. With the right hand supporting the garment, the mean probability assigned to the two-hand phase rose from **56.1% to 62.4%** (60.2% unmodified). In both interventions the left jaw never closed in nine predictions. Its timing stayed unchanged in all 20 pairs. With the left hand supporting, three changes in timing left the total pass count unchanged.

This intervention tests sensitivity to one internal signal at one checkpoint. The model still had access to images and proprioception. The results leave open whether a new viewpoint would improve a physical grasp. [Paired summary](intervention.csv)

## 2. Check the examples before scoring actions

I screened 48 validation demonstrations from seven recording groups. I grouped candidates by the supporting side and the demonstrated closure time, then reviewed fixed and wrist views. Both visible evidence of support and a usable trajectory were required. I kept short windows separate. The recovery recordings used in training were excluded from this evaluation.

| Holding hand | Candidates | Empty jaw | Unclear contact | Only 24 steps | Trajectory excluded | Valid 32 steps | Episodes contributing |
|---|---:|---:|---:|---:|---:|---:|---:|
| Left | 170 | 14 | 62 | 4 | 1 | 89 | 40 |
| Right | 52 | 29 | 18 | 1 | 0 | 4 | 4 |

The 93 windows share source episodes. Recording conditions can differ across sides. Each right-hold example accounts for **12.5 percentage points** of the balanced single-seed score. This makes a ranking sensitive to one prediction. [Screening totals](screen.csv)

## 3. Score timing and retention of commands

At 20 Hz, each prediction covers 32 steps (1.6 s). An opening at or below 0.30 counts as closed. The supporting jaw must stay closed. The free jaw must first close within four steps (200 ms) of the demonstrated closure and stay closed to the end. This criterion uses only jaw commands. A passing prediction can miss the cloth in space.

I trained a follow-up DiT with a history of visual and gripper observations, a prediction of which hand to keep closed, and auxiliary supervision for the reaching motion and jaw closure. Joint13 continued from Joint12 epoch 9. The comparison below uses the recorded Joint12 epoch 8 validation baseline. Several training choices changed together, so their individual effects remain unresolved.

| Checkpoint | Left holds, right closes | Right holds, left closes | Balanced | Five seeds, left holds | Five seeds, right holds | Balanced over five seeds |
|---|---:|---:|---:|---:|---:|---:|
| Joint12 epoch 8 | 48/89 | 0/4 | 27.0% | 258/445 | 3/20 | 36.5% |
| Joint13 epoch 2 | 48/89 | 0/4 | 27.0% | 249/445 | 1/20 | 30.5% |
| Joint13 epoch 4 | 54/89 | 0/4 | 30.3% | 283/445 | 3/20 | 39.3% |
| Joint13 epoch 6 | 61/89 | 0/4 | 34.3% | 311/445 | 1/20 | 37.4% |

Each balanced score is half the sum of the two directional rates. The first three score columns use seed 17231. The five-seed columns include seeds 17231 through 17235 on the same windows. The apparent ranking reverses between epochs 4 and 6.

**Where did the right-hold predictions fail?** At Joint13 epoch 4, the model assigned the correct holding role in 4/4 windows, kept that jaw closed in 2/4 and closed the other jaw on time in 1/4. Zero met the complete command criterion. The median 3-D error of the reaching hand at the reference closure was 92.1 mm. These diagnostics overlap. They cannot be added as mutually exclusive causes. [Checkpoint counts](commands.csv)

## 4. Recovering examples for the underrepresented direction

I revisited a separate group of 49 candidate regrasp windows recorded on 2 November. These were wearable demonstrations in which the right hand could support the shirt while the left approached again. A second approach could follow a slip, a deliberate release or an empty first grasp. I kept these candidates separate from the 93 validation windows and the 215 physical robot deployments.

I reconstructed each gripper's pose and checked whether both arms could follow the motion using inverse kinematics (IK). I tried solving in time order and from the end of the window backward. For each example I kept a continuous solution from one traversal. Reversing the solve order changes the initial joint configuration for the solver. It leaves the demonstrated action in its original time order.

| Selected IK traversal | Full 32 steps | Partial 14–31 steps | No action target | Usable action steps |
|---|---:|---:|---:|---:|
| Forward | 16 | 8 | 0 | 677 |
| Reverse | 1 | 4 | 0 | 126 |
| Neither | 0 | 0 | 20 | 0 |
| Total | 17 | 12 | 20 | 803 |

I masked the invalid steps in partial trajectories. A full-window filter would retain 544 target steps. The additional 259 steps come from 12 shorter windows. The remaining 20 candidates supply only auxiliary observations, such as measured positions and jaw openings. The counts describe the available training targets. Demonstrating improved recovery would require new physical tests. [Length histogram by solver traversal](regrasp_lengths.csv)

## 5. Reproduce the arithmetic

From the repository root, run `python3 report/evidence/contact/audit.py`. The script checks the selection totals and the command rule at its boundaries, then recomputes the balanced rates and counts of retained action steps from aggregate data. The CSVs contain summaries of recorded evaluations. The model weights, raw validation video and per-step predictions are outside this release. Replaying the model requires those inputs.

The [physical archive](../README.md#physical-runs) concerns 215 earlier hardware deployments. The [technical report](../../report_en.pdf) presents both experiments. A future test would randomize whether a robot takes an additional wrist view before the second grasp and score fabric retention on reserved layouts under equal time budgets.

## 6. Equal-count comparisons before retraining

**20 December 2026.** I checked the last Joint13 checkpoint before starting Joint14. I held the number of examples per side equal in each panel. The 24-step test uses five scenes per side and a timing tolerance of three steps. The 32-step test uses four per side with a tolerance of four steps and requires a usable trajectory. The same eight scenes appear in both panels. One additional right-hold example has sufficient jaw observations for the shorter test but an incomplete arm trajectory. I kept the original 89/4 analysis above separate.

| Checkpoint | Horizon | Left holds, fixed | Right holds, fixed | Left holds, five seeds | Right holds, five seeds |
|---|---:|---:|---:|---:|---:|
| Joint13 epoch 8 | 24 | 2/5 | 0/5 | 13/25 | 0/25 |
| Joint13 epoch 11 | 24 | 3/5 | 0/5 | 14/25 | 0/25 |
| Joint13 epoch 8 | 32 | 3/4 | 0/4 | 15/20 | 2/20 |
| Joint13 epoch 11 | 32 | 3/4 | 0/4 | 15/20 | 2/20 |

The fixed seed is 17231. The five-seed totals include that prediction. Each pass requires the supporting jaw to stay closed and the other to close on time and remain closed. The right-hold result at 32 steps was unchanged across the two checkpoints. Different horizons change both the sample composition and the scoring rule. Comparing their scores cannot isolate a horizon effect.

### How many training targets did the rescan recover?

| Source | Full windows | Partial windows | Valid action steps |
|---|---:|---:|---:|
| 2 November regrasp subset in section 4 | 17 | 12 | 803 |
| Other 2 November windows | 2 | 0 | 64 |
| Additional reviewed windows | 15 | 9 | 677 |
| Total | 34 | 21 | 1,544 |

The 29 regrasp windows above are included in the 55 additional windows. I recovered the last row of source-specific counts by subtracting the two November subsets from 1,544 valid steps. Full windows account for 1,088 steps and partial windows add 456. Joint14 training started from Joint13 epoch 11. The table of command scores reports only the pre-training baseline for this comparison. Whether the new training data improve physical regrasping remains untested.

Run `python3 report/evidence/contact/current_checks.py` to validate the [panel counts](equal_sides.csv) and [training groups](recovery_groups.csv) against the November histogram. The released counts support arithmetic checks only. [Proposed physical test](../view_choice.md)
