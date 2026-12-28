# Protocol and implementation

## Evaluation map

The table maps the archived 262-frame evaluation to its saved results. Fresh runs default to 256 frames per segment, with PyTorch 2.8.0 and CUDA 12.8 as the target model environment.

| Manuscript | Output | Source |
| --- | --- | --- |
| Table I and Eq. 3 | protocol/features.json | geometry.py, features.py, eyelids.py |
| Tables II and III, Figure 4 | II.csv, III.csv, fig4.csv, fig4.pdf | Three appearance folds, three classifier seeds |
| Table IV | IV.csv | Two adapted baselines and AvatarLeak on the common observations |
| Tables V, VI and VII | V.csv, VI.csv, VII.csv, averages.csv | Main five user folds. In VI, full means unseen and seen allows appearance exposure |
| Table VIII, Figure 5 | VIII.csv, fig5.npz, fig5.pdf | Equal weight per avatar setting |
| Table IX | IX.csv | One branch removed at a time |
| Figure 6 | fig6.csv, fig_duration_end.pdf | Final continuous intervals of increasing duration |
| Table X | X.csv | Main reference and three independently processed encodings |

Entries in folds.csv retain fold, method, application scope, avatar family, domain and trial count. reproduce.py reads the numeric arrays, computes results and optionally checks them against reference/. The reference CSVs are regression fixtures derived from the archive. They are never used to calculate predictions.

## Observation and features

At 20 Hz each new segment has 256 frames. The four segment starts are evenly spaced over the feasible start range. The three 128-frame windows begin at offsets 0, 64 and 128 in each segment. The native Human archive contains longer tracks. Anime and Furry tracks generally contain four preselected segments. For sparse tracks, resample.py uses the original source frame indices to recover the required frames before smoothing. Short recordings can have overlapping segments. Archived checks explicitly use the original segment length of 262 and window offsets 0, 67 and 134. Semantic columns are listed in protocol/landmarks.csv. Column indices refer to the intermediate detector exports, including the 34-column Human subset.

Linear interpolation and exponential smoothing precede eye-based alignment. A window has 36 coordinate signals and 22 geometric signals. Each has 11 statistics, with two correlations for each of nine signal pairs, totaling 656. The 260 relation features exclude the 396 coordinate statistics. The separate blink branch computes 241 local and 241 sequence-level statistics. For the main analysis, eye-closure normalization and sequence-level statistics use the available track for each record. Table IV uses the common sampled observations for every method, including these statistics. This distinction explains the two cross-type, cross-application AUCs of 65.07 and 64.85.

Within each training partition, the selector robustly scales candidates per type, normalizes each window and averages within a record. The score is the user effect size times the nonnegative cross-type consistency margin, divided by one plus the type and appearance effect sizes. The margin is the difference between mean cross-type distances for different and identical users divided by their sum. See encoder.invariant_order. The 128 selected columns receive a new transform and an eight-dimensional projection.

The general and blink branches use robust scaling. The paired projection uses a rank-to-Gaussian transform. Component vectors are centered across coordinates and normalized before weighted concatenation. General motion, avatar-consistent motion and blink weights are 3, 2 and 2. The code retains the projection signs of each archived encoder for direct checks.

## Closed world

The candidate set contains all 45 participants. Within each type, five test appearances rotate across three appearance folds. Training uses ten appearances per type. Seen splits include the test appearances. Unseen splits withhold them. Session 1 is used for fitting and Session 2 for testing. Accuracy averages avatar types, seeds and folds equally. Figure 4 error bars are standard deviations across appearance folds after averaging the three seeds.

For each exposure use folds 1, 2, 3 and seeds 101, 102, 103. The saved learning rates and epoch budgets are in protocol/closed_*.npz. The default closed command fits the encoder and classifier. Only --archive-262 loads an archived encoder, and adding --refit to that command fits the original sampling configuration again. The ablation options are --drop general, --drop avatar and --drop blink. Each fits a new head with the retained representations. The four --baseline choices stgcn, cnn, cnn_lstm and transformer use a 12 by 18 by 22 tensor of window statistics. They run for 80 epochs by default. A shorter --epochs value is a smoke test.

## Open world

Use folds 1 through 5. Both sessions of 36 participants are used for training. The nine held-out participant IDs per fold are evaluated across sessions. Five test appearances per type remain fixed. test has the same meaning for the seen and unseen appearance models. The training IDs listed under train_seen allow those appearances. The matched pairs in protocol/open_*.npz fix the negative choice as well as the positive choice. A negative replaces only the Session 2 identity while preserving its avatar and application. Reused positive pairs are retained to reproduce the weighting. Trial rows are dependent.

A video pair receives one global cosine score and one symmetric mean of the best two local scores per window, with a single match for a single available window. The score is (global + 3 local) / 4. Ties share a threshold and EER uses linear interpolation. Compute a ROC for each reference user and ordered type setting. Average directions within each domain, then domains and folds equally. Same-app and cross-app use 5 and 20 ordered application combinations. All pools the 25 combinations before computing each ROC. Table VIII averages nine settings for application and three settings within each appearance or type family. Figure 5 interpolates TPR on a shared 501-point TNR grid. Its plotted crossing of the mean curve can differ from mean per-user EER.

The archived observation-duration data cover 6,737 records that each contain at least 80 seconds. Both members of every matched trial block must be available for every duration. Use end_6p4, end_10, end_20, end_40 or end_80. The final contiguous clips have 1, 3, 6, 12 and 24 windows. Stride is 64 frames with an extra end-aligned window where needed. Table X uses all 6,739 test records. clean is lossless FFV1, crf25 and crf40 are H.264. Compression effects compare against FFV1. The archive begins at derived observations, so replay does not transcode or rerun landmark detectors.

## Talking-head adaptations

Table IV averages the metrics for two training seeds within each domain. The five folds use identical cross-application pairs. Both adaptations use the same 18 landmarks. The implementation in talking.py includes score reconstruction, model definitions, sampling and training. Training uses the supplied fold choices and skips the original hyperparameter search.

* Avatar Fingerprinting, Prashnani et al., ECCV 2024. The temporal model follows the ID-Reveal architecture of Cozzolino et al. The adaptation consumes 153 pairwise distances. It uses 16 clips of 75 frames and compares the resulting 80 embeddings by mean negative Euclidean distance. The synchronized positive and shuffled-time objective runs for 100,000 Adam updates.
* Is It Really You?, Pedrouzo-Rodriguez et al., 2025. The 18-node graph uses training geometry. The triplet margin is 0.1. There are 24 evaluation clips of 50 frames. Scoring averages the pairwise cosine similarities. The selected epoch and learning rate for each fold and seed are listed in protocol/graph.json.

For a 256-frame segment, the 75-frame clips start at 0, 75, 150 and 181. The 50-frame clips start at 0, 50, 100, 150, 200 and 206. Training and testing use the same four sampled segments.

For both, use --fold 1 through 5 and --seed 0 or 1. To fit after preparing the inputs, use python src/talking.py --method graph --refit or replace graph with fingerprint. The --steps argument overrides the checkpoint budget in epochs or updates respectively. The implementations reproduce the common-input adaptations. They do not evaluate the original papers' native detector layouts or datasets.

## Reproduction boundary

The score archive is the reference for the submitted runs. Forward checks compare stored and recomputed scores numerically. New fits may differ because the release changes record and class order for pseudonymization, optimized linear algebra can change eigenvector orientations, and minibatch optimization is stochastic. The optional filtering analysis uses a different population of trials. It is reported separately.
