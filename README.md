# An LLM Agent for Simulated TEM Tilt Alignment

Guangyao Chen and Wenhao Yuan · ML for Microscopy Hackathon 3 · Challenge 1.28

[Paper](https://gary23ai.github.io/mh3-128-tem-alignment/Paper.pdf) · [Video with English captions](https://gary23ai.github.io/mh3-128-tem-alignment/) · [Sources and data](SOURCES.md)

[Audit individual reviews and sign warnings](sprint/README.md) with **python sprint/audit.py**. In a post hoc check, the lower displayed mean risk matched 32/32 recorded choices. A separate interval warning on recorded patterns withheld every beta direction and still retained one wrong alpha direction.

## Revised study with a learned response model

Run **python revision/audit.py** to verify Table 1 and the six response groups in Figure 2 from recorded observations, using the standard library. With the dependencies below, **python revision/runner.py** replays all commands on the simulator, fits the response prior and checks each bounded review. No model credentials or instrument access are needed.

| Controller | First 48 trials | Second 48 trials | Total images |
| --- | ---: | ---: | ---: |
| Minimum risk | 170 | 185 | 355 |
| Learned response and stopping cost | 163 | 172 | 335 |
| Learned response with selective Claude review | 161 | 172 | 333 |
| Learned response with numerical fallback | 160 | 179 | 339 |

Each policy aligned all 96 trials without a false stop. The learned response saved 20 frames over the original minimum-risk policy. Claude selected the alternative command once in 32 reviews, saving two additional frames in the first batch and none in the second. A separate stress test with unfamiliar actuator responses exposed failures. The simulator provides no evidence of safe operation on a physical stage.

[Methods and reproducibility](revision/README.md) · [Agent decisions, first batch](revision/records/locked-reviews.json) · [Second batch](revision/records/confirm-reviews.json)

## Initial 72-trial study

Claude Code and Codex choose bounded tilt commands using measured motion and estimated residuals. In 72 simulated trials, the agent aligned every trajectory in 265 frames, compared with 284 for the matrix controller and 255 for the minimum-risk rule. We compare all three and separately test pole estimates on 17 recorded patterns. No physical stage was controlled.

Run python agent/audit.py with Python 3.11+ from the extracted directory. It verifies prompt and response hashes, choice sets, execution and paired comparisons using the standard library. Run python agent/paper.py to check the initial 72-trial comparison. The revised paper uses revision/audit.py for Table 1 and Figure 2. Open agent/Replay.html locally for the per-step decisions. No account, model calls, hardware or network access is needed for these checks.

See agent/README.md for live reproduction and the figure script. The sections below document the earlier numerical pipeline and its separate evaluation sets. Their totals use different starting positions from the initial 72-trial LLM comparison.

---

# When should a tilt estimate be withheld?

Checking a Kikuchi pattern atlas against an independent band fit

We compare two ways to estimate crystal tilt and withhold corrections when their evidence conflicts. Across four held-out regions, the combined errors were 0.93° and 0.37°. In a separate digital twin, a controller learning coupled motion and lag aligned all 240 starts in 900 frames. Fixed gain aligned 239 in 1,031 frames.

## Check the reported results

Run "python check.py" in this directory with Python 3.12. This quick check uses only the standard library and the included measurement summaries in reference/. It recomputes endpoints without the original image files. The raw scans are distributed by the challenge providers.

## Run the analysis from data

[Challenge brief](https://github.com/KalininGroup/2026_ML_for_Microscopy/blob/1f534a229ef7a149782220b2094428c85e434ff6/1.%20Data%20Analysis%20%26%20Reconstruction/1.28_Kikuchi%20Line%20Identification%20for%20On-Axis%20Crystal%20Alignment/1.28_README.md) · [Data source](https://zenodo.org/records/25202751)  
Purdue University · Rosa E. Díaz and Roy D. Peña

Extract Hackathon Files.zip. Pass the Hackathon Files directory containing the FluCam .emi files and Unknown subfolder. Two byte-identical duplicates are excluded. Main estimates use newly computed leave-region-out thresholds. The team-supplied invert_frames_b2c0e95.json provides band flags for leave-one-tilt-out and unknown frames. main_metrics_bc20b30.json supplies experimental calibration for the older line-crossing simulator. The tables include 19 frames. Band candidate angles are radians, rho is in pixels, pole offsets use x right and y down. Delta angles equal estimated on-axis angles minus estimated tilt in degrees. Half-widths are empirical. Declined corrections are blank. The detector flag and the final decision gate refer to different tests.

Use a fresh extraction on Linux with Bash, Python 3.12 and a CPU. The full workflow writes to results/ and leaves the compact reference untouched. From the directory containing this README, run

~~~bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
bash run.sh "/absolute/path/to/extracted/data"
~~~

The last step runs the analysis and checks the regenerated measurements. Use "python check.py results" to repeat the numeric checks. The full analysis uses local files only. No cloud account, instrument, access token or scoring service is needed to run the scripts. Tests on the same data do not measure generalization to new acquisitions.

## Provenance

We developed this project during the hackathon, 15–17 December 2026. The supplied measurements and the published methods cited here predate this analysis. The baseline uses numerical tools. In the additional agent experiments, Claude Code and Codex selected actions during inference through subscription logins. Their decisions are archived in agent/records.

Wenhao Yuan developed the main implementation. Guangyao Chen coordinated the independent replay and additional checks.

The analysis can be checked offline using the bundled results. Python dependencies appear in requirements.txt. Code and data credits are in SOURCES.md.

## Learning experiment

The main estimate retains the atlas and joint band check, with band-only beta errors reported separately. A simulated online controller reduced total frames from 1,077 to 918 but aligned 272 rather than 273 of 280 starts. Both methods had zero false stops. On 160 new simulated starts testing motion faults, all three controllers aligned every run. Fixed, adaptive and guarded policies used 580, 516 and 523 frames. Coupling and lag then exposed a failure. On 40 lagged starts the adaptive controller aligned only 32, versus all 40 for fixed gain. We recommend a coupled response estimator for the simulator. On six conditions with 40 new starts each, it aligned 240 of 240 in 900 frames versus 239 in 1,031 frames for fixed gain and 230 in 1,081 frames for independent gain learning. These are development simulations with no physical movement.

Run python check_learning.py for a quick check of the archived learning results, using only the standard library. See [the implementation, controls and limitations](extension/README.md). Run bash learn.sh with the same data path after the main analysis.
