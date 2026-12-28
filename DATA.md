# Private data format

The paths below describe the private archive. Set AVATARLEAK_PROTOCOL to its protocol directory. The code repository includes only feature definitions, landmark mappings and graph settings under protocol/.

The study uses rendered motion from the public p-Blend study described in the manuscript. The distributed observations begin at the landmark or descriptor level. The original videos, third-party avatar assets, source blendshape coefficients, detector training images, detector binaries and participant correspondence keys are excluded. These data are pseudonymized. Behavioral measurements and pairwise scores may allow linkage. Please keep the data within the authorized review environment. No general data redistribution license is granted by this package.

## Sampling

Fresh runs use the 18-point tracks and source frame indices in Baselines/observation.npz. The four 256-frame segments are selected by source time. The available Human sequences are smoothed before sampling. For Anime and Furry, the stored indices identify frames in the preselected ranges. The new baseline inputs use freshly computed per-track scales and timestamps. Precomputed descriptors, scores, embeddings and codec features in the private archives belong to the 262-frame evaluation.

## Indexing

protocol/records.csv contains 20,222 rows. Each integer id is the row number, starting at zero. participant and avatar are independent pseudonyms. The five applications and the Human, Anime and Furry categories are retained. Session 1 has 10,113 recordings and Session 2 has 10,109. Missing combinations have no placeholder rows.

* protocol/open_F.npz and closed_EXPOSURE_F.npz contain global record indices. The open arrays left and right index records.csv directly. label is 1 for genuine and 0 for impostor. Adjacent pairs are matched blocks in positive then negative order. duration is a Boolean mask over these rows.
* Experiments contains numeric NumPy archives. Closed ranks have shape (3, number of test videos), in seed order 101, 102, 103 and test-index order. Open full, seen, common and baseline score arrays follow the trial rows. The ablations and codecs follow the cross-type cross-application subset. The end arrays use the duration mask. Encoder selected indices refer to the zero-based blink candidate list in protocol/features.json.
* Descriptors batches begin at the row in the file name. Each stores up to 600 recordings with base of shape (N, 12, 656) and blink of shape (N, 12, 482). Each entry is float32.
* Landmarks batches hold up to 90 variable-length tracks in points of shape (frames, 18, 2). The j-th track uses points[offset[j]:offset[j+1]]. Missing or rejected coordinates are NaN and are repaired before feature extraction. Shards are storage partitions independent of the evaluation folds.
* Conditions contains common batches with updated sequence features and general feature replacements for matched inputs. Each fold batch stores ids and quality in FFV1, CRF 25, CRF 40 order. end_ids indexes the duration arrays. Each condition packs 656 general and 128 fold-selected blink values along its last axis.
* Baselines contains both talking-head models as numeric state arrays, test embeddings, original time indices, per-record scales, and corrected common-input rows for 470 tracks. Other common tracks are reconstructed from Landmarks. The underlying frame numbers are local offsets, without recording dates.

## Source audit

The original user folds are disjoint by participant ID. Six pairs of source motion recordings have identical contents under different IDs. The flag column groups both members of each pair and their renderings. Zero indicates no such match in this audit. These groups cover 539 rendered rows across the bank, including 180 open-world test records. In folds 1–5, the counts of test records whose matching source also appears on the training side are 30, 15, 0, 0 and 15. Matching a motion source does not imply identical rendered pixels. The archive makes no assignment of the disputed recordings to either person.

For the test-only check, drop a whole matched block whenever either observation in either trial is flagged. With the original fitted models this leaves 1,961,000 cross-type cross-application trial rows and yields 65.14% AUC and 38.99% EER. The corresponding same-avatar same-application result is 76.47% AUC and 30.21% EER. Filtering only the test side does not remove training exposure. For a train-and-test exclusion use the separate --refit --exclude-flagged option for individual folds. Original and filtered outputs are stored separately.
