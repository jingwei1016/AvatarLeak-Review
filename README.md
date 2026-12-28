# AvatarLeak

Anonymous review artifact for *AvatarLeak: Identity Inference through a Facial Expression Side-Channel in Blendshape-Driven Avatars in Virtual Reality*.

This repository starts with 18 two-dimensional landmark tracks from rendered avatar videos. The review data cover 45 participants, 45 appearances, three avatar types, five applications and two sessions. The observation unit is a rendered recording. The same underlying motion can be rendered on multiple appearances.

New training and evaluation use four **256-frame segments** at 20 Hz. Each segment contributes three 128-frame windows starting at offsets 0, 64 and 128. The model environment targets **PyTorch 2.8.0 with CUDA 12.8**.

## Quick start

Use Python 3.10 or 3.11 in a fresh environment. Run commands from the directory containing this README. The table replay uses NumPy, SciPy, pandas, scikit-learn and Matplotlib. PyTorch is only needed for the models. The scripts work offline after setup.

    python -m venv .venv
    source .venv/bin/activate
    python -m pip install -r requirements.txt
    python src/demo.py

The demo generates a synthetic 18-point track, repairs missing coordinates, extracts 12 windows with 656 general and 482 candidate blink features each, and tests the EER calculation. It does not estimate performance on study participants. To test the classifiers and matcher on synthetic inputs, run the following commands.

    python -m pip install -r requirements-model.txt
    python src/smoke.py --device cuda

The model requirements select the cu128 wheel from the PyTorch package index. The GPU check prints the runtime and device. For a CPU-only check omit `--device cuda`. Training uses CUDA when available and accepts `--device cpu`.

## Private study index

The code repository contains the feature definitions and aggregate reference results. Participant records, fold assignments, trial pairs, scores, fitted models and observation archives are kept separately. All commands below require authorized access to the corresponding private files.

Set AVATARLEAK_PROTOCOL to the directory containing records.csv and the open and closed split files. For example, with a private index in a sibling directory, run

    export AVATARLEAK_PROTOCOL="../study-index"
    python src/verify.py --protocol-only

## Training with 256-frame segments

Place the companion archives beside this directory. Install the landmark tracks and the frame indices in Baselines.zip. The commands below rebuild the descriptors, select blink features on the training partition and fit new encoders. They do not load archived projections or classifier scores.

    python src/install.py ../Baselines.zip ../Landmarks-01.zip ../Landmarks-02.zip ../Landmarks-03.zip ../Landmarks-04.zip ../Landmarks-05.zip
    python src/resample.py --check-only
    python src/resample.py
    python src/run.py open --fold 1
    python src/run.py open --fold 1 --drop blink
    python src/run.py open --fold 1 --condition common
    python src/run.py open --fold 1 --condition seen
    python src/run.py closed --fold 1 --exposure seen --seed 101
    python src/run.py closed --fold 1 --exposure unseen --seed 101
    python src/run.py closed --fold 1 --baseline cnn_lstm --seed 101

Use the matched four-segment input (`--condition common`) for comparisons with the two talking-head adaptations. Build their point bank once, then refit each baseline for the desired fold and seed.

    python src/talking.py --build-inputs
    python src/talking.py --method graph --refit --fold 1 --seed 0
    python src/talking.py --method fingerprint --refit --fold 1 --seed 0

New feature and point caches live under `results/segments_256/`. New identification and verification outputs go to `results/runs/segments_256/`. See [Methods](METHODS.md) for the remaining folds and seeds.

## Replaying the archived evaluation (262 frames per segment)

The aggregate results in `reference/` and the table below come from the archived 262-frame runs. The 256-frame configuration requires fresh training and evaluation to obtain its own results. The duration and compression checks use the archived model and condition-specific features.

With the index, only Experiments.zip is needed to reproduce the evaluation tables and curves. The installer also accepts absolute paths.

    python src/install.py ../Experiments.zip
    python src/verify.py
    python src/reproduce.py --check
    python src/figures.py

On Windows, activate the environment with .venv\Scripts\activate. Alternatively, extract the companion ZIPs directly into this directory, retaining their data/ subdirectories. AVATARLEAK_DATA may point directly to the directory containing Experiments/, Descriptors/ and the other bundles.

The replay computes metrics from saved trial scores and per-record ranks. It checks the results against regression fixtures in reference/. It writes CSVs and three evaluation plots under results/paper/. No training is needed for this check.

| Output | Protocol | Expected result (%) |
| --- | --- | --- |
| II.csv | Closed, seen appearances | 27.80 Top-1, 47.03 Top-3 |
| II.csv | Closed, unseen appearances | 19.88 Top-1, 37.32 Top-3 |
| averages.csv | Same unseen appearance and same application | 76.17 AUC, 30.48 EER |
| IV.csv | Matched input, cross-type and cross-application | 64.85 AUC, 39.22 EER |
| averages.csv | Main cross-type and cross-application | 65.07 AUC, 39.08 EER |
| fig6.csv | Final 6.4, 10, 20, 40 and 80 s | 58.07, 59.61, 61.60, 62.20 and 63.44 AUC |
| X.csv | FFV1, CRF 25 and CRF 40 | 64.82, 64.78 and 59.59 AUC |

See [Methods](METHODS.md) for protocols, the mapping of files to tables, and the two input treatments. See [Data](DATA.md) for the array schema and source audit.

### Optional archive checks

| Companion files | Added capability |
| --- | --- |
| Experiments.zip | Ranks, paired scores, selected features and fold-specific encoders |
| Descriptors.zip | Train and test on the full 20,222-record descriptor bank |
| Conditions.zip | Matched input, duration and quality features |
| Landmarks-01.zip through Landmarks-05.zip | All 18-point input tracks split into five independently extractable shards |
| Baselines.zip | Two talking-head adaptations, weights, test embeddings and input corrections |

For the encoder, classifier and graph experiments, install the model dependencies. A CPU can run the checks. Full refits and neural training are more demanding.

    python -m pip install -r requirements-model.txt
    python src/smoke.py
    python src/install.py ../Descriptors.zip ../Landmarks-01.zip
    python src/data.py
    python src/run.py open --archive-262 --fold 1 --quick
    python src/run.py open --archive-262 --fold 1

The default landmark check regenerates all 656 general and 482 candidate blink features for one record of each type. Run python src/data.py --limit 0 with all five landmark shards to check every record. For a full installation run the following after installing the three archives above.

    python src/install.py ../Conditions.zip ../Baselines.zip
    python src/install.py ../Landmarks-02.zip ../Landmarks-03.zip ../Landmarks-04.zip ../Landmarks-05.zip
    python src/verify.py --all

The archived input checks use separate caches. Add `--archive-262` to the corresponding training command to use the archived observations. The quick check scores 128 open-world trials.

    python src/run.py open --archive-262 --fold 1 --condition end_6p4
    python src/run.py open --archive-262 --fold 1 --condition crf40
    python src/talking.py --archive-262 --method graph --fold 1 --seed 0
    python src/talking.py --archive-262 --method fingerprint --fold 1 --seed 0
    python src/talking.py --archive-262 --build-inputs
    python src/talking.py --archive-262 --method graph --forward --quick
    python src/talking.py --archive-262 --method fingerprint --forward --quick

## Source overlap and sensitivity

The five open-world splits have disjoint participant IDs. A source audit identified six pairs of matching tracking sequences under different participant IDs. The archive retains the paper splits and flags both sides. The first command below excludes all affected matched pairs at evaluation only. The second reselects blink features and refits the encoder after excluding flagged training and test records for one fold. Results are written separately.

    python src/reproduce.py --exclude-flagged-test
    python src/run.py open --archive-262 --fold 1 --refit --exclude-flagged

The separate study archives contain pseudonymized behavioral data. Use the supplied files for authorized review only. Do not try to identify participants or redistribute the data. The data contain no raw tracking coefficients, participant names, footage or audio.
