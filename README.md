# Selective Cross-Network Transfer for First-Contact Ranking in Temporal Graphs

This branch contains the implementation for the TKDE research manuscript. The earlier HRCSR implementation is preserved on the [hrcsr branch](https://github.com/autumn1005-steam/All-Source-Pre-Training/tree/hrcsr).

## Task and models

Given a sender and a timestamp, the model ranks previously observed receivers that the sender has never contacted. Each target uses two frozen source encoders and 32 labeled target cases per fit. The target learns a local correction and two nonnegative coefficients. We evaluate hits and truncated reciprocal rank on the same eligible candidates across methods.

- features.py, paths.py, basket.py, timed.py and walk.py build the history views.
- model.py and selective.py implement the source encoders, target optimization and residual test.
- guard.py and policy.py replay the controller with a moving local reference.
- evaluation/ contains the paired comparisons, temporal resampling, budget sweep and recurrence analysis.
- baselines.py, lambda_rank.py, memory.py and compare_all.py implement the broader comparisons after checking endpoint order.

## Installation and inputs

Use a fresh checkout, Python 3.10 and an isolated environment. The reference GPU configuration used PyTorch 2.9.1 with CUDA 12.8 and TF32. Install a build of PyTorch appropriate for your hardware. Allow at least 100 GB of free disk for intermediate arrays and additional space for checkpoints. Training can be expensive.

    python -m pip install -r requirements.txt
    python -m pip install torch==2.9.1
    python run.py all --dry-run

The data loaders retrieve CSV files from [WeiChow/DyGraphs](https://huggingface.co/datasets/WeiChow/DyGraphs). The primary targets are UCI, Enron, MOOC, Wikipedia, Reddit, LastFM and Contacts. CanParl, USLegis and Bitcoin are additional targets. The manifests in rolling/ and extra/rolling/ contain the SHA-256 hashes used by feature extraction. The repository distributes source code and hash manifests. Raw logs, per-event traces, trained checkpoints and the manuscript are excluded.

## Rebuilding the experiments

Run from the repository root. Use a clean working copy for a fresh run because several training scripts reuse results that already exist. The following stages are sequential. The command `python run.py all` runs the same sequence.

    python run.py prepare
    python run.py reference
    python run.py train
    python run.py report
    python run.py extended

1. Prepare the seven primary logs and construct candidate features from strictly earlier timestamps.
2. Fit the Paths reference and create its comparison ranks and within-timestamp slots.
3. Fit the pooled encoders, calibration and controls, and the budget-matched training variants.
4. Compute the main reports, replay the feedback policies, and generate the paired and cutoff figures.
5. Evaluate the three additional networks, train the comparator models, apply the direction check and generate the remaining figures.

## Reading the results

Positive is Calibrated. PositiveNull is Shuffled. The matched local comparison is combinedLocal128. Plain is Paths. Before direction checking, evaluation/joint.csv reports W for hits recovered from two simultaneous control misses and L for losses on two simultaneous hits. The per-target contribution is (W - L) / n. Macro estimates weight the seven targets equally. The other component compares decisions where the controls disagree. See evaluation/intervals.csv for 5,000 paired time-block draws summarized as percentile intervals.

- evaluation/stability.csv and evaluation/three.csv report repeated recoveries and the stricter comparison adding Paths.
- evaluation/accounts.csv and evaluation/replay.csv record group balances and the seven policy settings. The free setting keeps the lead test and removes the slot restriction.
- routes/leaderboard.csv uses the uniform direction check. Compare only rows evaluated under the same protocol.
- figures/ contains the architecture and the feature projection. figures_src/figures/ contains the three paired ranking graphics.

The report and figure stages were checked against saved experimental ranks. The release assembly also checked regenerated reference slots and rankings against the original baseline files. GPU refits may vary with hardware and library versions. The pipeline does not require author credentials or access to a private dataset.

