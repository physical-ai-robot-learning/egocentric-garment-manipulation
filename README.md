# Learning to grasp and spread a T-shirt with two robot arms

I use wearable human demonstrations to teach two reBot B601-DM arms when to close their jaws and how to move together. The fixed-camera clip below shows a DiT policy holding opposite sides of a blue T-shirt and spreading the fabric. [Technical report (PDF)](report/report_en.pdf) · [한국어 보고서](report/report_ko.pdf) · [한국어 개요](README_ko.md)

[![Two real reBot grippers holding a blue T-shirt as the fabric stretches between them](media/bimanual_spread_20261204_175332.gif)](media/bimanual_spread_20261204_175332.mp4)

**Physical robot, 4 December 2026.** Both sides of the shirt move with the grippers as the measured distance between the jaw tips increases from **269 to 435 mm**. The continuous clip plays at 4× capture speed. It ends during the spread. [Play MP4](media/bimanual_spread_20261204_175332.mp4) · [Recording and timing](media/README.md#bimanual-spread-on-4-december-2026)

## From a person's hands to robot actions

I adapted BrikHMP18's HandUMI grippers with wrist sensing and a jaw encoder, aligned the camera and robot clocks, and reconstructed both jaw tips in the robot's base frame. In the marker-based pipeline, a fixed RGB-D camera tracks the hands when fabric obscures the wrist cameras. Cartesian action labels preserve the target geometry before inverse kinematics maps a prediction to robot joints. [Calibration and pipeline](docs/pipeline.md) · [Hardware and method credits](ATTRIBUTION.md)

## What the evaluations measure

| Evidence | Result |
|---|---|
| Physical DiT deployment | 215 distinct runs from 29 November through 4 December had video, a run summary and transmitted commands. Starting conditions varied and task outcomes were unscored. |
| DiT trajectory prediction | On 1,882 starting frames from 48 held-out demonstrations, epoch 47 had higher jaw-close F1 (0.490 vs 0.467), while epoch 55 had lower mean fingertip error (43.62 vs 44.26 mm). The clip uses epoch 55. |
| FoldNet++ on human demonstrations | Epoch 11 predicted a sustained 2 cm rise of both closed jaws on 13 of 20 selected positive demonstrations, up from 10 at epoch 10. This measures predicted motion on human data. |

[December results and denominators](docs/status_2026-12-06.md) · [Earlier replay and contact experiments](docs/results.md)

## Code availability

The public release contains reports, recordings and experimental evidence. See the full record for research access to the implementation and data. [Detailed experiments](EXPERIMENTS.md) · [License](LICENSE) · [Citation](CITATION.cff)

<a name="hardware-and-attribution"></a>
<a name="latest-robot-run-interim-report-7-november"></a>
<a name="license-acknowledgements-citation"></a>
<a name="physical-robot-and-policy-evaluation--6-december-2026"></a>
<a name="pipeline"></a>
<a name="results"></a>
<a name="status-28-november-2026"></a>
<a name="tag-free-conversion-12-november"></a>
<a name="what-changed-and-why-short-decision-log"></a>
<a name="what-is-in-this-repository"></a>
<a name="what-stages-3-and-replay-look-like"></a>
[Section-by-section experiment notes](EXPERIMENTS.md)
