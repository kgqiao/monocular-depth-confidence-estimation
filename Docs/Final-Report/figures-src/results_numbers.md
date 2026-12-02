# Numbers behind Section 5

Written by `build_results.py`. Intervals: 95%, bootstrap over scenes, 2000 resamples.

## Checks (rubric gate 2)
- 18 score files share the same 35,927 images, the same labeled cells per image, and the same oracle area per image.
- m6-maxdepth50: 35,927 images, 88,841,189 labeled cells (the others: 88,841,189), 33,022,214 wrong (the others: 33,074,770); oracle area 0.0997 (the others: 0.1059). Its error is measured on a depth clipped at 50 m, so its AUSE and AURG are not comparable.
- Reproduces every mean and interval of `confhead/results/results_table.csv`.

## Evaluation set
- day: 111 scenes, 26,553 images, 66,877,912 labeled cells, 2,519 per image, 34.8% wrong
- rain: 24 scenes, 5,796 images, 12,329,985 labeled cells, 2,127 per image, 34.6% wrong
- night: 15 scenes, 3,578 images, 9,633,292 labeled cells, 2,692 per image, 57.4% wrong
- all: 150 scenes, 35,927 images, 88,841,189 labeled cells, 2,473 per image, 37.2% wrong
- images with one class only (no AUROC): {'m1-features-only': 21, 'run-v1-radar': 21, 'flip_baseline_v2': 21}
- images with fewer than 2 labeled cells: 0; minimum labeled cells in an image: 784

## Main comparison (all validation images)
- oracle gain over random (AUSE + AURG): 0.1059 [0.1017, 0.1100]
- flip_baseline_v2: AUSE 0.0630 [0.0599, 0.0660]  AURG 0.0429 [0.0408, 0.0451]  AUROC 0.710 [0.704, 0.716]  ECE 0.349  Brier 0.346  recovers 40.5% [39.2, 42.0] of the oracle gain
- m1-depth-only: AUSE 0.0329 [0.0306, 0.0355]  AURG 0.0730 [0.0701, 0.0759]  AUROC 0.814 [0.806, 0.822]  ECE 0.157  Brier 0.169  recovers 68.9% [67.2, 70.6] of the oracle gain
- m1-temporal-only: AUSE 0.0372 [0.0346, 0.0399]  AURG 0.0687 [0.0659, 0.0713]  AUROC 0.795 [0.787, 0.804]  ECE 0.165  Brier 0.180  recovers 64.9% [63.1, 66.6] of the oracle gain
- m1-features-only: AUSE 0.0280 [0.0261, 0.0300]  AURG 0.0779 [0.0748, 0.0808]  AUROC 0.843 [0.836, 0.850]  ECE 0.126  Brier 0.150  recovers 73.5% [72.2, 74.8] of the oracle gain
- m1-no-temporal: AUSE 0.0280 [0.0262, 0.0300]  AURG 0.0778 [0.0748, 0.0808]  AUROC 0.844 [0.837, 0.851]  ECE 0.126  Brier 0.149  recovers 73.5% [72.2, 74.8] of the oracle gain
- run-v1-radar: AUSE 0.0278 [0.0259, 0.0298]  AURG 0.0781 [0.0750, 0.0810]  AUROC 0.846 [0.839, 0.853]  ECE 0.127  Brier 0.149  recovers 73.7% [72.4, 75.0] of the oracle gain

### Paired differences, all validation images
- m1-features-only minus flip_baseline_v2: AUSE -0.03495 [-0.03680, -0.03311]  AURG 0.03495 [0.03311, 0.03680]  AUROC 0.1337 [0.1292, 0.1382]
- run-v1-radar minus flip_baseline_v2: AUSE -0.03517 [-0.03698, -0.03333]  AURG 0.03517 [0.03333, 0.03698]  AUROC 0.1366 [0.1323, 0.1410]
- run-v1-radar minus m1-features-only: AUSE -0.00021 [-0.00041, -0.00002]  AURG 0.00021 [0.00002, 0.00041]  AUROC 0.0029 [0.0021, 0.0037]
- m1-no-temporal minus m1-features-only: AUSE 0.00001 [-0.00017, 0.00019]  AURG -0.00001 [-0.00019, 0.00017]  AUROC 0.0008 [0.0003, 0.0014]
- m1-depth-only minus flip_baseline_v2: AUSE -0.03008 [-0.03189, -0.02829]  AURG 0.03008 [0.02829, 0.03189]  AUROC 0.1043 [0.0999, 0.1084]
- m1-depth-only minus m1-features-only: AUSE 0.00488 [0.00421, 0.00563]  AURG -0.00488 [-0.00563, -0.00421]  AUROC -0.0294 [-0.0328, -0.0264]
- m1-temporal-only minus m1-features-only: AUSE 0.00917 [0.00824, 0.01017]  AURG -0.00917 [-0.01017, -0.00824]  AUROC -0.0480 [-0.0531, -0.0433]
- m1-temporal-only minus m1-depth-only: AUSE 0.00430 [0.00346, 0.00510]  AURG -0.00430 [-0.00510, -0.00346]  AUROC -0.0186 [-0.0218, -0.0154]
- AUSE reduction of m1-features-only against flip, all: 55.5% [53.7, 57.3]
- AUSE reduction of m1-features-only against flip, day: 54.9% [52.7, 56.8]
- AUSE reduction of m1-features-only against flip, rain: 63.2% [60.1, 66.4]
- AUSE reduction of m1-features-only against flip, night: 49.8% [44.7, 54.4]
- the depth-only head closes 86% of the AUSE gap between flip and m1-features-only

## Conditions
### day (111 scenes, 26,553 images); oracle gain 0.1014 [0.0974, 0.1056]
- flip_baseline_v2: AUSE 0.0571 [0.0543, 0.0601]  AURG 0.0443 [0.0420, 0.0466]  AUROC 0.715 [0.708, 0.722]  ECE 0.331 [0.318, 0.345]  Brier 0.329 [0.316, 0.343]  recovers 43.7% [42.2, 45.1]
- m1-features-only: AUSE 0.0257 [0.0239, 0.0279]  AURG 0.0756 [0.0724, 0.0788]  AUROC 0.851 [0.844, 0.858]  ECE 0.124 [0.120, 0.127]  Brier 0.146 [0.142, 0.150]  recovers 74.6% [73.0, 76.0]  AUSE minus flip -0.0313 [-0.0330, -0.0297]
- run-v1-radar: AUSE 0.0256 [0.0237, 0.0277]  AURG 0.0758 [0.0726, 0.0789]  AUROC 0.854 [0.848, 0.861]  ECE 0.124 [0.120, 0.127]  Brier 0.145 [0.142, 0.149]  recovers 74.8% [73.3, 76.1]  AUSE minus flip -0.0315 [-0.0331, -0.0300]
- run-v1-radar minus m1-features-only: AUSE -0.00018 [-0.00044, 0.00006]  AUROC 0.0030 [0.0020, 0.0041]
### rain (24 scenes, 5,796 images); oracle gain 0.1004 [0.0917, 0.1087]
- flip_baseline_v2: AUSE 0.0663 [0.0609, 0.0719]  AURG 0.0341 [0.0284, 0.0395]  AUROC 0.714 [0.703, 0.726]  ECE 0.321 [0.294, 0.345]  Brier 0.319 [0.293, 0.342]  recovers 33.9% [29.9, 37.4]
- m1-features-only: AUSE 0.0244 [0.0221, 0.0268]  AURG 0.0760 [0.0689, 0.0830]  AUROC 0.855 [0.844, 0.866]  ECE 0.125 [0.120, 0.131]  Brier 0.146 [0.139, 0.152]  recovers 75.7% [73.9, 77.3]  AUSE minus flip -0.0419 [-0.0468, -0.0374]
- run-v1-radar: AUSE 0.0244 [0.0220, 0.0269]  AURG 0.0760 [0.0689, 0.0829]  AUROC 0.858 [0.848, 0.869]  ECE 0.127 [0.121, 0.133]  Brier 0.145 [0.138, 0.151]  recovers 75.7% [73.9, 77.4]  AUSE minus flip -0.0419 [-0.0468, -0.0375]
- run-v1-radar minus m1-features-only: AUSE -0.00003 [-0.00024, 0.00022]  AUROC 0.0030 [0.0021, 0.0039]
### night (15 scenes, 3,578 images); oracle gain 0.1483 [0.1381, 0.1564]
- flip_baseline_v2: AUSE 0.1013 [0.0947, 0.1075]  AURG 0.0469 [0.0417, 0.0521]  AUROC 0.662 [0.646, 0.676]  ECE 0.531 [0.520, 0.543]  Brier 0.518 [0.507, 0.529]  recovers 31.7% [28.9, 34.2]
- m1-features-only: AUSE 0.0508 [0.0470, 0.0550]  AURG 0.0975 [0.0860, 0.1072]  AUROC 0.764 [0.738, 0.787]  ECE 0.149 [0.137, 0.162]  Brier 0.185 [0.174, 0.199]  recovers 65.7% [61.6, 69.1]  AUSE minus flip -0.0505 [-0.0578, -0.0429]
- run-v1-radar: AUSE 0.0501 [0.0462, 0.0544]  AURG 0.0982 [0.0866, 0.1081]  AUROC 0.766 [0.739, 0.790]  ECE 0.150 [0.140, 0.162]  Brier 0.184 [0.174, 0.197]  recovers 66.2% [62.1, 69.7]  AUSE minus flip -0.0513 [-0.0585, -0.0437]
- run-v1-radar minus m1-features-only: AUSE -0.00075 [-0.00114, -0.00030]  AUROC 0.0022 [0.0006, 0.0037]
### Between conditions (other scenes, so unpaired)
- m1-features-only, night minus day, ause: 0.0251 [0.0209, 0.0298]
- m1-features-only, night minus day, auroc: -0.087 [-0.113, -0.064]
- m1-features-only, night minus day, ece: 0.026 [0.013, 0.039]
- m1-features-only, rain minus day, ause: -0.0013 [-0.0045, 0.0018]
- m1-features-only, rain minus day, auroc: 0.004 [-0.009, 0.016]
- m1-features-only, rain minus day, ece: 0.002 [-0.005, 0.008]
- m1-features-only, night minus rain, ause: 0.0264 [0.0220, 0.0313]
- m1-features-only, night minus rain, auroc: -0.091 [-0.118, -0.065]
- m1-features-only, night minus rain, ece: 0.024 [0.011, 0.038]
- flip_baseline_v2, night minus day, ause: 0.0443 [0.0373, 0.0509]
- flip_baseline_v2, night minus day, auroc: -0.054 [-0.070, -0.038]
- flip_baseline_v2, rain minus day, ause: 0.0092 [0.0030, 0.0151]
- flip_baseline_v2, rain minus day, auroc: -0.001 [-0.014, 0.011]
- flip_baseline_v2, night minus rain, ause: 0.0350 [0.0260, 0.0436]
- flip_baseline_v2, night minus rain, auroc: -0.052 [-0.071, -0.034]

## Ablations: AUSE minus the baseline run-v1-radar, all validation images (units of 1e-4)
- run-v1-radar-repeat: AUSE 0.0278  delta +0.4 [-0.6, +1.4]   AUROC diff 0.0001 [-0.0003, 0.0005]
- run-v0-no-radar: AUSE 0.0279  delta +0.5 [-0.7, +1.7]   AUROC diff 0.0002 [-0.0003, 0.0006]
- m1-no-depth: AUSE 0.0277  delta -0.6 [-2.3, +1.1]   AUROC diff -0.0002 [-0.0009, 0.0005]
- m1-no-temporal: AUSE 0.0280  delta +2.3 [+0.7, +3.9]   AUROC diff -0.0021 [-0.0028, -0.0014]
- m1-features-only: AUSE 0.0280  delta +2.1 [+0.2, +4.1]   AUROC diff -0.0029 [-0.0037, -0.0021]
- m1-no-features: AUSE 0.0316  delta +37.5 [+32.0, +43.3]   AUROC diff -0.0223 [-0.0261, -0.0191]
- m1-depth-only: AUSE 0.0329  delta +50.9 [+44.4, +58.4]   AUROC diff -0.0323 [-0.0355, -0.0294]
- m1-temporal-only: AUSE 0.0372  delta +93.9 [+84.6, +103.8]   AUROC diff -0.0509 [-0.0558, -0.0463]
- m1-seed1: AUSE 0.0277  delta -0.9 [-2.0, +0.2]   AUROC diff 0.0002 [-0.0004, 0.0008]
- m2-radar-lidar-fit: AUSE 0.0280  delta +1.5 [+0.3, +2.9]   AUROC diff 0.0027 [0.0021, 0.0034]
- m2-radius0: AUSE 0.0279  delta +0.5 [-0.6, +1.5]   AUROC diff -0.0003 [-0.0009, 0.0002]
- m2-radius2: AUSE 0.0278  delta -0.5 [-1.6, +0.7]   AUROC diff 0.0001 [-0.0006, 0.0006]
- m2-sweeps1: AUSE 0.0279  delta +0.8 [-0.1, +1.8]   AUROC diff 0.0005 [-0.0000, 0.0011]
- m3-tau005: AUSE 0.0290  delta +12.3 [+10.0, +14.6]
- m3-tau02: AUSE 0.0275  delta -3.4 [-5.9, -1.1]
- m6-quarter-data: AUSE 0.0277  delta -0.7 [-2.2, +0.6]   AUROC diff -0.0018 [-0.0024, -0.0013]
- per condition, the runs whose interval excludes zero over all images:
  - m1-no-temporal: day +1.2 [-0.8, +3.0]  rain +2.5 [+0.8, +4.1]  night +10.0 [+4.2, +15.5]
  - m1-features-only: day +1.8 [-0.6, +4.4]  rain +0.3 [-2.2, +2.4]  night +7.5 [+3.0, +11.4]
  - m1-no-features: day +34.9 [+28.8, +42.2]  rain +24.3 [+18.6, +30.1]  night +78.9 [+69.7, +87.5]
  - m1-depth-only: day +43.1 [+36.9, +50.1]  rain +38.9 [+30.3, +49.0]  night +128.6 [+115.7, +141.5]
  - m1-temporal-only: day +84.9 [+75.2, +95.9]  rain +77.9 [+68.2, +87.5]  night +185.9 [+167.2, +205.6]
  - m2-radar-lidar-fit: day +1.4 [+0.0, +3.0]  rain -1.6 [-3.2, -0.1]  night +7.2 [+2.5, +12.4]
  - m3-tau005: day +13.3 [+10.4, +16.6]  rain +9.1 [+5.3, +12.8]  night +10.2 [+5.9, +14.1]
  - m3-tau02: day -4.3 [-7.3, -1.6]  rain -0.7 [-5.4, +3.9]  night -0.5 [-5.3, +3.9]

## Calibration (raw probabilities, no correction for the class weight)
- m1-features-only: all ECE 0.126 [0.123, 0.129] Brier 0.150 [0.146, 0.154]  day ECE 0.124 [0.120, 0.127] Brier 0.146 [0.142, 0.150]  rain ECE 0.125 [0.120, 0.131] Brier 0.146 [0.139, 0.152]  night ECE 0.149 [0.137, 0.162] Brier 0.185 [0.174, 0.199]
- m1-no-temporal: all ECE 0.126 [0.123, 0.129] Brier 0.149 [0.145, 0.153]  day ECE 0.123 [0.120, 0.126] Brier 0.145 [0.142, 0.149]  rain ECE 0.126 [0.120, 0.132] Brier 0.146 [0.139, 0.152]  night ECE 0.148 [0.136, 0.161] Brier 0.184 [0.173, 0.198]
- run-v1-radar: all ECE 0.127 [0.124, 0.130] Brier 0.149 [0.145, 0.153]  day ECE 0.124 [0.120, 0.127] Brier 0.145 [0.142, 0.149]  rain ECE 0.127 [0.121, 0.133] Brier 0.145 [0.138, 0.151]  night ECE 0.150 [0.140, 0.162] Brier 0.184 [0.174, 0.197]
- all: share of wrong cells 0.372; Brier of a constant prediction at that share 0.234
- day: share of wrong cells 0.348; Brier of a constant prediction at that share 0.227
- rain: share of wrong cells 0.346; Brier of a constant prediction at that share 0.226
- night: share of wrong cells 0.574; Brier of a constant prediction at that share 0.245

## Failures: images and scenes where flip has the lower AUSE than the camera-only head
- all: 2.2% of images (793 of 35,927)
- day: 1.8% of images (480 of 26,553)
- rain: 1.7% of images (98 of 5,796)
- night: 6.0% of images (215 of 3,578)
- CAM_BACK: 0.6% of images; AUSE head 0.0227, flip 0.0610; AUROC head 0.871
- CAM_BACK_LEFT: 3.7% of images; AUSE head 0.0331, flip 0.0670; AUROC head 0.826
- CAM_BACK_RIGHT: 3.4% of images; AUSE head 0.0329, flip 0.0669; AUROC head 0.821
- CAM_FRONT: 0.3% of images; AUSE head 0.0137, flip 0.0433; AUROC head 0.905
- CAM_FRONT_LEFT: 2.9% of images; AUSE head 0.0339, flip 0.0720; AUROC head 0.815
- CAM_FRONT_RIGHT: 2.3% of images; AUSE head 0.0320, flip 0.0677; AUROC head 0.823
- in the lost images: 0.524 of labeled cells wrong, 2,630 labels per image, oracle gain 0.1216 (all images: 0.1059)
- scenes where flip has the lower mean AUSE: 0 of 150
  - scene-0777 (day): head 0.0672, flip 0.0825
  - scene-1073 (night): head 0.0488, flip 0.0708
  - scene-0097 (day): head 0.0565, flip 0.0868
  - scene-1060 (night): head 0.0672, flip 0.1043
  - scene-0924 (day): head 0.0514, flip 0.0801
- day: per-scene AUSE of the head from 0.0123 to 0.0672, of flip from 0.0258 to 0.1112
- rain: per-scene AUSE of the head from 0.0140 to 0.0400, of flip from 0.0402 to 0.0962
- night: per-scene AUSE of the head from 0.0398 to 0.0672, of flip from 0.0708 to 0.1241

