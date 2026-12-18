# Selective review for simulated TEM alignment

The revised experiment separates the effect of a learned motion model from the effect of a language model choosing between two bounded commands. All trajectories are virtual. No microscope or hardware controller is connected.

## Verify the numbers without rendering

From the repository root, run the standard-library audit.

~~~bash
python revision/audit.py
~~~

It compares the initial minimum-risk replay with the earlier 72-test archive. It then checks matched starts and seeds, allowed choices, the eight-frame budget, bounded motions and terminal states in two batches of 48 trials. Each batch has eight starting positions and six actuator conditions. The two batches test new starting positions under the same six kinds of actuator response used for model development.

**Table 1.** Both batches achieved 48/48 successful alignments per policy without false stops. Each entry below is a frame count.

| Policy | First batch | Second batch | Overall |
| --- | ---: | ---: | ---: |
| Minimum predicted risk | 170 | 185 | 355 |
| Learned response with stopping cost | 163 | 172 | 335 |
| Selective language review | 161 | 172 | 333 |
| Numerical fallback | 160 | 179 | 339 |

**Figure 2.** Each response group contains 16 trials per policy across the two batches.

| Actuator | Minimum risk | Learned | Review | Fallback |
| --- | ---: | ---: | ---: | ---: |
| Nominal | 48 | 49 | 49 | 48 |
| Slower | 73 | 61 | 61 | 64 |
| Reversal loss | 54 | 54 | 54 | 55 |
| Rotation | 53 | 55 | 55 | 57 |
| Memory | 59 | 56 | 54 | 55 |
| Mixed | 68 | 60 | 60 | 60 |

The baseline and learned policies differ by 20 images. Of the 32 requested reviews, the language model changed the choice once, saving two images in a first-batch memory trial. Every second-batch choice kept the learned proposal. The data offer little evidence that selective review adds repeatable savings beyond the numerical model. The numerical fallback was designed after seeing the first batch. Only the second batch evaluates that variant on fresh starts.

## Recompute the full controller decisions

Install the dependencies in the [root instructions](../README.md). Run from the repository root.

~~~bash
python revision/runner.py
python revision/summarize.py
~~~

The runner refits the prior from [development trajectories](../agent/records/runs/tem-v2/results.json), recreates start positions and actuator noise, and feeds each observed pole measurement to the controller. It recomputes all proposed actions and compares the numerical state at each requested review against the [first](records/locked-reviews.json) and [second](records/confirm-reviews.json) decision records. It applies a recorded choice only if the allowed actions and displayed numerical state match. The simulator checks each command, final angle and termination. No subscription or network access is required.

Each trial in records/ stores the start index, scenario, seed, initial coordinates, outcome, final angle and frame sequence. Frames contain the observed two-axis pole offset, source and simulator random state after image rendering. Nonterminal control steps also include the recorded command label and two-axis action for auditing. Random states reproduce actuator jitter. The planner sees measured errors and action histories only. The comparison uses the same recorded response for a given observed state. It cannot predict what a new language-model call would choose.

The runner writes fresh traces under response-output/. The summary script resamples starting positions 20,000 times, keeping all six conditions at each start together, and compares results against [the archived summaries](records/summary.json). In the second batch, selective review and learned-only control both won 15, tied 28 and lost 5 trials relative to minimum risk. The grouped 95% bootstrap interval for their mean frame difference against minimum risk was [−0.396, −0.146]. This interval reflects variability across starting positions.

For an optional, slower CPU replay that regenerates the diffraction images and refits the reader, use this command. It checks regenerated measurements against the archive and stops if the states drift outside tolerance. Numerical differences in the renderer or dependencies can change near-tied decisions.

~~~bash
python revision/runner.py --render --workers 3
~~~

## Decision rules

1. [plans.py](plans.py) fits six response models from development data with regularized terms for axis coupling, memory and reversal loss. For successful terminal frames without an observed residual in the trajectory log, it approximates that residual as zero with reduced weight. Actuator labels identify the training groups. The controller receives no actuator label at test time.
2. The observed response updates the posterior after each move. The controller considers the original actions, the posterior mean inverse and inverses for the three most probable responses. It minimizes 0.40 times mean predicted error, plus 0.12 times its weighted 80th percentile, plus 0.19 times a smooth failure penalty. The penalty affects command selection only. The reader calls for stopping below 0.10° and the simulator verifies the terminal angle against 0.15°.
3. During the first three feedback steps, review is eligible when the leading response probability is below 0.925 and the empirical and broad-prior proposals differ by more than 0.075°. Claude Code saw rounded current and previous motion, relative confidence, expected errors, downside and soft failure estimates. It could select P for the learned proposal or the specified alternative. The review criterion favored P unless its downside warranted reverting. The language model could not initiate a stop. A numerical guard instead checks response compatibility and concentration before using the learned proposal.
4. [guard.py](guard.py) applies the numerical guard in a separate arm. A poor match to every learned response or low posterior concentration triggers fallback to the broad-prior controller within its original action window.

## Transfer limits

The following stress tests substitute noisy direct pole measurements for the diffraction renderer. Run after installing the same dependencies.

~~~bash
python revision/pilot.py
python revision/stress.py
python revision/known.py
python revision/transfer.py
~~~

The first random combination of gain, rotation, memory and reversal loss yielded 144/144 successes in 635 frames for minimum risk versus 141/144 in 696 for the learned model. A fresh transfer panel yielded 143/144 for each, using 620, 660 and 620 frames for minimum risk, learned response and numerical fallback, respectively. With the original six response types on fresh starts, those policies used 504, 471 and 481 frames, all 144/144. These tests omit language review. Generalization to a physical device or an unseen class of motions is unestablished.

