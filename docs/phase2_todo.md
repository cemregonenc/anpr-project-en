# Phase 2 To-Do – 3 failures each (from MVP testing)

Confirm or replace each item after the 10-image test (`docs/week4_test_log.md`).

## Doğukan Yeni – Vision
1. **Type classifier fails on Turkish street cars** – 10-image test: 16/35 types correct (46%) vs 93.7% on val. Classic cars (Murat 124, Tofaş, Mercedes W123) and taxis → truck/van; car ↔ van confusion; minivan → suv. Confirms the earlier worries (car ↔ van, SUVs from one source): the training crops are mostly South Asian traffic. → add Turkish street car crops (classic models, taxis, minibuses, SUVs from several sources) to cls_data and retrain.
2. **Vehicles cut off at the image edge get random types** (bus, motorbike, truck). → skip the type (show "vehicle") when the box touches the image edge or is very small.
3. **Motorbike and small plates** – the 20-image test missed a clearly visible motorbike plate; the 10-image test found one but could not read it (two-line, small). Far/small car plates improved in Week 5 (plate_v2b: hard-test recall 0.61 → 0.72) but are still the weakest case. → add motorbike plate images to the plate set; two-line reading with Cemre.


## Cemre Gönenç – Builder
Checked against the 10-image test (`docs/week4_test_log.md`): 10/13 plates read correctly, **0 wrong readings** – every miss was "found but no text".
1. **Small or motion-blurred plates are not read** – confirmed: 2 of the 3 misses (test_01: small Renault plate far away; test_04: Mini, motion blur). Week 5 adaptive threshold raised hard-30 from 4/30 to 14/30, but this is still the main OCR failure. → upscale small crops more (3–4x) before OCR; try a super-resolution step; add a "plate seen but unreadable" label in the app instead of an empty cell.
2. **Two-line motorbike plates** – confirmed: test_10 motorbike plate not read, while the two-line car plate in test_08 was read correctly. Motorbike plates are smaller and square, so the two rows are tiny. → crop each row separately and read them one by one; add motorbike plates to the hard-30 set (with Doğukan's motorbike plate images).
3. **Replaced – old item 3 is fixed.** Frame text (TR band, dealer names) used to be added to the plate; Week 5 fix "find the plate inside longer text" took the 300-plate set from 24.7% to 91.3%, and the 10-image test had 0 wrong readings. **New item 3: cars without a readable plate are counted more than once in video** – in the Week 6 main video 42 rows vs ~22 real cars: tracks that break (truck passing in front) can only be merged when a plate was read. → merge broken tracks by position/time and vehicle type as well, not only by plate.

## Progress (Weeks 5–6)
- Vision 1 (small plates): more Turkish plates + Open Images hard cases + augmentation → `models/week5_data_and_retrain.ipynb`
- Builder 1 (blurry/dark): sharpening, CLAHE, thresholding as fallback → `ocr/week5_hard_plates.ipynb`
- Builder 2 (two-line plates): reader joins rows top to bottom; character datasets include two-line plates for testing
