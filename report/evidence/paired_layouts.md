# Paired hardware test of training labels on fixed garment layouts

**Status.** Prospective pilot. No paired hardware outcomes are available for the comparison below.

The question is whether a policy trained on fused jaw-tip labels retains fabric at both jaws more often than a policy trained on linearly interpolated marker positions. A second question is whether any advantage persists when the initial shirt placement changes. Compare trained policies on the physical robot using the same garment and camera geometry.

## Freeze the comparison

1. Use the same demonstrations, valid time windows, images, jaw states, architecture, training seed, initialization, compute budget and checkpoint selection rule for both policies. Vary only the reconstructed position labels. Record the two weight digests, code revision and deployment settings. The comparison concerns this particular pair of trained policies.
2. Before examining outcomes, photograph a reference layout and two reserved layouts, for example a translated shirt and a rotated shirt. Mark the table frame, shirt center, orientation and sleeve positions. Record the intended shift, angle, permitted reset error and common time limit. Save a pre-command photo for every trial. A layout qualifies as held out only if its specified placement was excluded from both training and model selection. If training poses cannot be reconstructed, call it a test placement and report the measured change. Limit conclusions to the layouts actually tested.
3. Four pairs per layout give a 24-run pilot. Each pair starts with two separate resets to the same photo. One policy runs after each reset. Randomize pair order and balance which policy runs first within every layout. Lock the allocation and protocol before the first trial. Use an existing local operator and the normal hardware setup.

## Prepare the sheets

From the repository root, choose a seed and a new folder. This command creates an operator schedule and a separate scoring sheet with opaque clip IDs.

```sh
python3 report/evidence/paired_layouts.py prepare pilot --layouts reference translated rotated --pairs 4 --seed 1731
```

Keep the operator schedule, filenames that reveal policy identity, and the randomization seed away from the reviewer until scoring is locked. Record all assigned trials. Save synchronized fixed and wrist views plus measured joints, including the free shirt before the first command. Record any reset deviation, stop, retry or operator contact. Retain every assigned ID even if a trial never starts.

## Score the first attempt

The first attempt starts at the first command and ends at the first clear miss, loss after acquisition, operator intervention, time limit or qualifying hold. A later regrasp cannot rescue a first-attempt miss. Use the first frame showing fabric held by both jaws as the separation reference. Score **yes** when fabric visibly follows both jaws and joint measurements show at least 100 mm of additional separation continuously for at least 1.0 s. During that hold require synchronized views of both contacts, a largest fixed-view exposure gap of at most 1.0 s, and no visible release before the interval ends. Use actual timestamps.

Score **no** for an observable miss, release before the threshold, intervention to complete the task, or timeout on an adequately recorded attempt. Use **unknown** when visibility, timing, a technical stop or a reset outside tolerance prevents a decision. Use **unrun** if the scheduled trial never started. Score using anonymized clips and joint traces, recording the contact-reference time, hold boundaries, minimum gain, maximum exposure gap and reason against each clip ID in the review notes. Keep the documented outcome even if another attempt is filmed.

## Report the result

Fill the outcome column in `blind.csv`, lock the scores, then join them to the allocation.

```sh
python3 report/evidence/paired_layouts.py score pilot
```

Report yes, no, unknown and unrun counts for each layout and policy. Report paired counts for both policies meeting the endpoint, fusion only, interpolation only, neither, and pairs that could not be compared. If one trial was unrun, the pair counts as unrun even if its partner is unknown. For fully scored pairs, the paired difference is (fusion only − interpolation only) divided by the number of fully scored pairs. Publish those denominators and the missing outcomes alongside the difference. With four pairs per layout a single discordant pair changes its estimate by 25 percentage points when all four are scorable. This pilot can identify failures worth reproducing; a precise estimate across garments, layouts or training seeds requires further sampling.

[Archived observations by policy step](README.md#repeated-observations-at-the-same-policy-step) · [Prepare and score](paired_layouts.py)
