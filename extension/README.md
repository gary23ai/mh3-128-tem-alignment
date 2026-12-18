# Learning experiment for problem 1.28

The main estimate retains the atlas and joint band check, with band-only beta errors reported separately. A simulated online controller reduced total frames from 1,077 to 918 but aligned 272 rather than 273 of 280 starts. Both methods had zero false stops. On 160 new simulated starts testing motion faults, all three controllers aligned every run. Fixed, adaptive and guarded policies used 580, 516 and 523 frames. Coupling and lag then exposed a failure. On 40 lagged starts the adaptive controller aligned only 32, versus all 40 for fixed gain. We recommend a coupled response estimator for the simulator. On six conditions with 40 new starts each, it aligned 240 of 240 in 900 frames versus 239 in 1,031 frames for fixed gain and 230 in 1,081 frames for independent gain learning. These are development simulations with no physical movement.

## Evaluation design

The controller changes actions in a geometric simulation only. It receives pole readings, commands and a nominal calibration. It estimates a response for each tilt axis by regularized online least squares. The prior is unit gain with weight 0.04 square degrees. An innovation bound limits the effect of a jump. Gains remain between 0.45 and 1.6. The rejection gate, maximum step of three degrees and budget of eight frames are unchanged.

We compare fixed and adaptive gain on matched starts and seeds. The original scenarios use a visible halo, disk-only view, low beta gain and an atlas origin fault. Three sensitivity tests use gain pairs (1, 1.4), (0.65, 1.3) and (0.55, 1). We count every frame including failed runs. Two refusals in succession trigger handoff. Alignment requires estimated angular error below 0.10 degrees and true final error at most 0.15 degrees. The virtual detector uses the earlier line-crossing check. In the injected atlas fault scenario the simulator passes the perturbed offset to the existing atlas consistency check. The adaptive estimator itself sees only readings and its own commands.

A second simulation compares fixed gain, adaptive gain and a guarded variant on 40 new starts. The guarded estimator applies the fitted response on an axis only after the sum of squared moves reaches 0.09 square degrees and the estimate differs from one by at least 0.15. The four conditions use nominal execution, reduced motion on both axes, 0.12 degrees of lost motion on reversals, or a change from gain (1.25, 0.75) to (0.65, 1.15) after two moves. No planted atlas offset enters this second test. A third series uses 40 new starts per scenario, either rotating the commanded displacement by ten degrees or blending the present command (70%) with the previous one (30%).

The final experiment uses matrix.py. A five-parameter online ridge fit estimates the four coefficients of motion response and a shared coefficient on the difference between the previous and current command. It clips the estimated lag to [0, 0.45] and the response singular values to [0.55, 1.7]. The controller inverts this model to compensate for predicted residual motion. Its only observations are detected poles. It has no access to true pose, scenario or hidden response gains. After seeing the previous failure we designed the new model and six additional simulations. The new seeds change the starts, but the simulator and fault families are shared. Nominal motion used 111 frames versus 107 for fixed gain, and reversals used 122 versus 116. Most savings came from lag and mixed disturbances. This test does not establish behavior on a real stage.



## Reproduction

Use the CPU environment in the main README. Run the main analysis first. Then, in the same directory, run

~~~bash
bash learn.sh "/absolute/path/to/extracted/data"
~~~

Results go to results/extension/. The files under extension/evidence/ are the archived data products. Run python check_learning.py results/extension to repeat the numeric summary on the new results. These are comparisons on the same acquisitions, with repeated attempts. No external test score is available.
