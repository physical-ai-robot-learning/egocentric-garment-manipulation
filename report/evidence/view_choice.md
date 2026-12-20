# When is one more wrist view worth taking?

**Proposed physical experiment · 20 December 2026 · No trials have been run under this protocol.**

In a [paired offline intervention](contact/README.md), changing the predicted probability of right-hand contact shifted the estimated task phase. Across four recorded scenes and five seeds per scene, it never changed the first closure of the other jaw. A new view could reveal where to put the free jaw even when changing a single probability leaves its command unchanged.

## Decision at the second grasp

Start with one jaw visibly supporting a shirt and the other free. The controller can reach immediately or take one view with the free wrist before choosing a grasp. The observation history includes the two wrist views, the fixed camera, arm pose and jaw openings. Estimate the joint distribution of the visible fold, the supporting contact and the positions of reachable edges. The key ambiguity is whether an apparently clear edge is a second layer of cloth.

For each candidate view, predict how the motion may disturb the shirt, how long it will take and which grasps will remain reachable. Update the state estimate for each possible observation, then score the best remaining grasp by its probability of retaining both contacts before the deadline. Compare the expectation over observations with the best immediate grasp under the same deadline. No additional view is needed when it cannot change the decision or improve predicted retention.

If the support slips during the view, update the support estimate before planning the next action. Count the loss against the assigned condition. This keeps the cost of sensing observable. The first test uses a stationary base. A mobile extension would allow base relocation and recompute visibility, travel time and arm reachability after each candidate motion.

## Matched comparison

Use independent, photographed initial layouts reserved before tuning. Recreate each layout for one attempt per condition. Counterbalance order across layouts within each holding side and record deviations at reset. Use the same frozen estimator, candidate grasps, motion limits and wall-clock budget in each condition.

| Condition | How the next observation is chosen |
|---|---|
| Fixed | Use the initial observation and attempt the best feasible grasp immediately. |
| Information | Select the feasible view with the largest expected reduction in uncertainty about the cloth configuration. |
| Task | Select a view only when its estimated chance of completing a retained spread exceeds that of acting now. |

On calibration layouts alone, fix the deadline, allowed views, reset tolerances and evaluation thresholds. Record the provisional grasp before any view, the final grasp, predicted success, time spent observing, identity of the supporting hand, and support loss during motion. Keep aborted attempts and timeouts in the assigned condition.

## What would count as evidence?

Start the clock before the view decision. On the first attempt, the free jaw must visibly acquire cloth while the original contact remains intact. Both contacts must persist through a gain of at least 100 mm in jaw separation for one second before timeout. Measure from the first frame showing both contacts. Score the synchronized video and joint traces without showing the reviewer the policy label. Use a separate outcome for gaps that prevent a contact judgment. The [archived interval analysis](retention.py) shows why visual coverage matters.

The primary comparison is Task versus Fixed on the same layouts. Count both succeeding, Task alone, Fixed alone and neither. Report the difference between the discordant counts per scorable pair, stratified by supporting hand. For unresolved pairs also give worst and best bounds by assigning each unresolved outcome to failure or success in turn, preserving known outcomes. Compare Task versus Information separately. If a layout is repeated, keep its repetitions together when estimating uncertainty.

Secondary measures are time to acquisition, change in grasp choice, support loss and the mean squared difference between predicted probability and observed success on scorable attempts. A better probability estimate with no increase in retained spreads would support improved calibration alone. A reduction in occlusion accompanied by more dropped shirts would count against the sensing strategy.
