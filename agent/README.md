# An LLM Agent for Simulated TEM Tilt Alignment

## Initial study with 72 held-out trajectories

The [revised study](../revision/README.md) uses two new groups of 48 trajectories each.

Run python agent/audit.py with Python 3.11+ from the extracted directory. It verifies prompt and response hashes, choice sets, execution and paired comparisons using the standard library. Run python agent/paper.py to check the initial 72-trial comparison. The revised paper uses revision/audit.py for Table 1 and Figure 2. Open agent/Replay.html locally for the per-step decisions. No account, model calls, hardware or network access is needed for these checks.

The first round tested separate controllers. Round two used the refined prompts and alternated models. The test uses new initial positions with the refined settings. See records/runs for requests, state batches, executed actions and results. See records/logs for anonymized case IDs and exact numerical prompts and replies. One request can contain multiple trajectories. Counts include 204 recorded action selections across all three rounds. A trace is evidence of a particular run. Independently sampled model replies may differ.

Run the original pipeline first and check results/v2.json. M is the fitted matrix, F direct, R rotation and gain, L lag, D deadband, S scalar gain, X scaled matrix and B the weighted response. The risk baseline chooses the smallest predicted residual among the same options. The geometric twin uses a different reader from the experimental images.

From the extracted root, python agent/agent_evidence.py agent/records/runs . regenerates the initial study figure with NumPy and Matplotlib. With Node installed, node agent/ui_check.cjs agent/Replay.html checks every recorded step against a minimal DOM.

## Optional fresh run on Windows

Use Python 3.11+, Docker Desktop with Linux containers, the Codex npm CLI signed into ChatGPT and Claude Code signed into a Pro or Max account. The archived Claude responses identify claude-opus-5-5. Codex reported the subscription default without a version. Fresh model decisions consume subscription quota and send numerical states to the respective services. No model API key or SDK is used. The numerical worker runs in a container with networking disabled. No microscope is connected.

Use the challenge inputs and run instructions in the parent README. Run the following from the root of the extracted archive, keeping the agent folder beside src. The host requests 7 CPUs and 11 GiB. Results and cached responses are placed in agent-rerun. Use a clean extraction for each independent trial to avoid cache reuse.

    docker build -t microscopy-local17:cpu -f agent/Dockerfile agent
    python agent/recompute.py tem-test

This replays the archived actions on freshly computed states and checks the full trajectory without invoking a model. Exact equality can depend on the CPU and numerical libraries. To request new model choices instead, use a separate clean extraction and run the following commands.

    python agent/decide.py tem-test
    python agent/review.py tem-test

The same commands accept tem-dev or tem-v2 for the earlier protocols. They do not replace records. The output of audit.py and paper.py always refers to archived decisions.
