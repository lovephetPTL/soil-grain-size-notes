# Soil Grain Size from Photos: experiment notes

Notes from the Kaggle competition
[Predicting Soil Grain Size Distributions from Images](https://www.kaggle.com/competitions/soil-grain-size-from-photos).
The competition has ended. This repository documents what was tried, what it scored and what did not work.

**Final result:** rank 412 of 1,071 teams, private score 42.048 (EMD, lower is better).

I joined about 10 days before the end, to learn how to work through a competition step by step, not to win.
This is a beginner's log. It is written to be honest about what the numbers can and cannot show.

## The task

Predict the cumulative grain size curve of a soil (percent of the soil that is finer than each of 11 sizes,
from 0.002 mm to 200 mm) from photographs of its surface. The score is the Earth Mover's Distance (EMD) between
the true and the predicted curve on a log-diameter axis.

* Training data: only **24 soils** (127 photos, each soil photographed 2 to 5 times with Motorola or Samsung phones).
* Test data: 10 soils photographed with iPhones. The public score uses 3 soils and the private score uses 7.
* A fixed mean curve scores about 89.9 on our validation.

## Final approach

1. Rescale every photo to the same physical scale (4.6 px/mm, so one pixel covers the same amount of soil in every photo).
2. Cut 224 px tiles (15 % border removed to drop the tray edge and the LED strip).
3. Embed each tile with DINOv2-small (768 numbers per tile) and average the tiles of each soil.
4. Standardise the features and fit a Ridge regression that predicts only **log10(d50)**
   (d50 = the size that splits the soil into two halves by weight).
5. Shift the average curve of the 24 training soils along the log-diameter axis to match the predicted d50, and make
   sure the result is a valid curve (between 0 and 100, never decreasing, ending at 100).

The final submission (seat 1) used 5 augmented versions of every training photo (flips, rotations, blue and yellow tints),
4-angle test-time augmentation and Ridge alpha = 1000. An oracle that knew the true d50 would reach about 18 EMD with this
method, so the bottleneck is predicting d50 from only 24 soils.

**Credit:** the idea "predict one coarseness number and shift the average curve" comes from the public notebook
[soil-psd-physics-not-deep-learning](https://www.kaggle.com/code/sadamtorres/soil-psd-physics-not-deep-learning)
by sadamtorres. The code here was written independently. Model: `facebook/dinov2-small`
(please check its model card for the license).

## Results

Lower is better. LOO-CV = leave-one-soil-out validation on the 24 training soils. "Cross-camera" = train on one phone,
test on the other. A dash in the Public/Private columns means the idea did not pass the pass/fail rule fixed before seeing
the result, so it was not submitted.

### Stage 1: features and what to predict

| Experiment | LOO-CV | Cross-camera | Public | Private | Verdict |
|---|---|---|---|---|---|
| Mean curve (baseline) | 89.9 | 90.8 | - | - | starting point |
| v1: DINOv2-small + Ridge, predicting 11 values | 43.3 | 48.1 | 53.06 | 53.23 | main reference |
| v2: gray-normalised photos | 42.3 | 45.2 | 62.69 | 63.28 | CV same, real score worse |
| kNN / Kernel Ridge | 35-75 | 47-82 | - | - | no gain |
| DINOv2-base | 44.0 | 48.7 | - | - | tie |
| Soils simulated from groups of tiles | 42-44 | 46-48 | - | - | tie |
| No StandardScaler | 42.0 | 46.6 | - | - | tie |
| Multi-scale texture features | 45-46 | 51-55 | - | - | no gain |
| DINOv2 + ResNet50 layer3 | 42.5 | 47.5 | 62.47 | 66.63 | much worse |
| DINOv2 small + base mix | 42.8 | 47.3 | 53.74 | 53.50 | tie |
| Multi-scale 448 px | 44.6-44.8 | 50.3-51.4 | - | - | tie or worse |
| Drop one training soil with a suspicious label | 43.0 (vs 43.3) | - | - | - | tie |
| Border 0 / Samsung white balance / gray | 42.6-43.4 | 47.4-48.5 | - | - | tie |
| ResNet50 layer3 only | 43.0 | 47.3 | - | - | tie |
| ResNet50 layer4 | 45.0 | 63.6 | - | - | tied to the camera |
| ConvNeXt, CLIP | 40.7-46 | 45-53 | - | - | tie |
| Several shallow layers combined | 42.2 | 46.3 | - | - | tie |
| **v4: predict log10(d50) only, shift the mean curve** | **40.0** | **44.7** | **42.15** | **44.90** | **win** |
| d50 from 6 texture numbers | 42.9 | 47.5 | - | - | failed the rule |
| d50 + weighted texture | 40.0-43 | 45-53 | - | - | not submitted |

### Stage 2: after predicting d50 only

| Experiment | Public | Private | Note |
|---|---|---|---|
| Original photos, alpha 200 (control) | 33.73 | 41.11 | lowest private score, but only 0.94 below the final one |
| Augmented photos, alpha 2000 | 34.63 | 43.91 | stronger brake, worse |
| **Augmented photos, alpha 3500 (selected, seat 2)** | 39.67 | 45.40 | worse than seat 1 |
| **Augmented x5 + 4-angle TTA, alpha 1000 (selected, seat 1)** | 32.40 | **42.05** | final score |
| Other colour and flip variants (3 runs) | 32.41-34.97 | 41.37-42.63 | close to each other |
| ResNet50 layer2 (4 runs) | 53.62-58.40 | 45.09-50.63 | no help |
| RF-DETR stone statistics + DINOv2 (2 runs) | 32.21 | 42.27 | identical to the digit, so probably the same prediction |
| RF-DETR stone statistics, alpha 2000 | 34.45 | 44.08 | no help |
| "router two seats" | 34.16 | 46.68 | worse (details not documented here) |

### The brake (Ridge alpha), same augmented recipe

| alpha | LOO-CV | Public | Private |
|---|---|---|---|
| 1000 | 42.7 | 32.40 | 42.05 |
| 2000 | 40.1 | 34.63 | 43.91 |
| 3500 | 39.3 | 39.67 | 45.40 |

A stronger brake looks better in LOO-CV, but the public and the private score both get steadily worse.

## What I learned (observations, not proofs)

1. **Changing what is predicted mattered most.** Predicting one number (d50) cut the private score from 53.23 to 44.90,
   about three quarters of the whole improvement (53.23 to 42.05). Fifteen different feature extractors all ended up
   in the same range (roughly 38-45 in LOO-CV).
2. **The public score (3 soils) exaggerates differences.** Public improved by 20.7 (53.06 to 32.40) while private
   improved by 11.2 (53.23 to 42.05).
3. **Better does not mean the reason is right.** Colour augmentation looked like the cause of the better public score,
   but the control (no colour augmentation, alpha 200) scored almost the same. All I can say is that colour was not needed.
4. **LOO-CV can point the wrong way.** It ranked the brake strength in the opposite direction of the real scores.
   Possible reason (not tested): the training soils come in families of near-duplicates.
5. **Deep layers can memorise the camera.** ResNet50 layer4 looked fine in LOO-CV (45.0) but reached 63.6 when trained on
   one phone and tested on the other, so cross-camera testing is needed.
6. **Differences of a unit or two are within noise** with 24 soils and 7 private soils. Among the DINOv2 + d50 variants the
   private score ranged from 41.1 to 45.4, and picking the best one after the fact is a trap.

## Working rules used

* Split by soil, never by photo (photos of one soil never sit on both sides).
* Fix the pass/fail rule before looking at the result.
* Always run a control row that must reproduce a known number, to catch silent bugs.
* Change one thing at a time. Compare per soil. Do not pick the best of many rows.
* No leaderboard probing.

## Not verified

* Reports that the test soils are clean sand and gravel, unlike the training soils, were not confirmed.
* Silt and fine sand could not be separated from the photos. Some soils look fine in photos but the lab data
  says they contain coarse stones.
* Measuring stones with SAM agreed with the lab data (r = 0.87 for stones of 8 mm or more) but did not help the model.
* Every number is from a single run per setting, with no repeated seeds.

## Kaggle notebooks

* Final submission, seat 1 (private 42.05): [dinov2-aug5x-tta4x-yellow-flip](https://www.kaggle.com/code/lovephet/soil-grain-size-xxx?scriptVersionId=373935090)
* Seat 2 (alpha 3500, private 45.40): [submit_aug_alpha 3500](https://www.kaggle.com/code/lovephet/soil-grain-size-2?scriptVersionId=374722952)
* Control (original photos, alpha 200): [v4 original photos alpha200](https://www.kaggle.com/code/lovephet/soil-grain-size-2?scriptVersionId=374834207)
* v4 (predict d50 and shift the curve): [v4_dinov2s_d50shift_ridge1000](https://www.kaggle.com/code/lovephet/soil-grain-size-1?scriptVersionId=372988848)

Not in this repository: the competition data (not redistributed; under the competition rules it is for non-commercial use) and model weights (DINOv2-small is downloaded from Hugging Face).

## AI assistance

This work was done in close collaboration with several AI assistants. The author is a beginner who does not write code.
The assistants proposed ideas and approaches, wrote the code and helped analyse the results. The author asked questions,
suggested directions, pasted and ran every piece of code step by step in Kaggle notebooks, checked the printed outputs,
compared the assistants' suggestions with each other, and decided what to keep or drop.

## License

MIT (see the `LICENSE` file).
