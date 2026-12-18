# Audit of selective review and real-image direction warnings

Run **python sprint/audit.py** from the repository root. This standard-library check uses the archived 32 review decisions and the earlier 17 labeled diffraction patterns. It does not call a model, drive hardware or render new images.

## Post hoc explanation of virtual choices

~~~python
from sprint.audit import lower_mean
choice = lower_mean(["P", "B"], {"P": [0.172, 0.364, 0.530],
                                "B": [0.166, 0.203, 0.819]})
assert choice == "B"
~~~

For each review state the function compares the first entry in each of the two allowed score vectors, the predicted mean residual. It returns None for equal or nonfinite means. Every stored choice matches the lower displayed mean, with 16/16 matches in the [first batch](../revision/records/locked-reviews.json) and 16/16 in the [second](../revision/records/confirm-reviews.json). No displayed means were tied. We identified this agreement **after** examining the review decisions. This checks the same 32 states and provides no independent performance estimate for new trajectories. The choice rule does not reproduce the full control policy or decide when review should occur.

The sole departure from the learned proposal was trial 20, frame 2, in the first batch under motion memory. The learner's highest response probability was 0.485. The language review selected B over P. Their predicted mean errors were 0.166° and 0.172°, respectively. Their weighted 80th percentiles were 0.203° and 0.364°. The script verifies an identical history and current measurement up to the decision. The review branch finished in three frames, the learned branch in five, and the original minimum-risk controller in three.

## Direction warnings on recorded patterns

~~~python
from sprint.audit import direction_warning
status = direction_warning(t0=-2.786, te=-3.6504, half_width=0.3574,
                           status="single", atlas=-3.6504, bands=-3.9618)
~~~

The function considers one axis in degrees. It withholds the sign when the reader abstained or the empirical interval for the correction includes zero. Optional channel inputs add a sign-disagreement veto. Directions use the reference tilt minus the estimated tilt. The check uses [leave-region-out records](../reference/v2.json) for 17 patterns at 14 distinct labeled tilts, with the original inv_outlier configuration. True labels enter only during scoring. Sign evaluation follows the original criterion of an absolute true correction greater than 0.25°.

| Axis | Inside empirical interval, all images | Wrong / scored, original reader | Wrong / scored, interval filter | Retained images after filter |
| --- | ---: | ---: | ---: | ---: |
| Alpha | 12/17 | 1/16 | 1/9 | 9/17 |
| Beta | 11/17 | 4/13 | Undefined | 0/17 |

Requiring both channel signs to agree made no further change. In the example above the estimated correction is positive, yet the labeled angle of −1.620° implies a correction of −1.166°. Both channels agree on the wrong direction despite the interval excluding zero. The beta filter retains no image. These are exploratory warnings with no calibration guarantee. They do not authorize a correction.

