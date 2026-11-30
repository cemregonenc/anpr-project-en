# Phase 2 To-Do – 3 failures each (from MVP testing)

Confirm or replace each item after the 10-image test (`docs/week4_test_log.md`).

## Doğukan Yeni – Vision
1. **Type classifier fails on Turkish street cars** – 10-image test: 16/35 types correct (46%) vs 93.7% on val. Classic cars (Murat 124, Tofaş, Mercedes W123) and taxis → truck/van; car ↔ van confusion; minivan → suv. Confirms the earlier worries (car ↔ van, SUVs from one source): the training crops are mostly South Asian traffic. → add Turkish street car crops (classic models, taxis, minibuses, SUVs from several sources) to cls_data and retrain.
2. **Vehicles cut off at the image edge get random types** (bus, motorbike, truck). → skip the type (show "vehicle") when the box touches the image edge or is very small.
3. **Motorbike and small plates** – the 20-image test missed a clearly visible motorbike plate; the 10-image test found one but could not read it (two-line, small). Far/small car plates improved in Week 5 (plate_v2b: hard-test recall 0.61 → 0.72) but are still the weakest case. → add motorbike plate images to the plate set; two-line reading with Cemre.


## Cemre Gönenç – Builder
1. **Blurry / dark plates** are read wrong even after cleanup. → Week 5: try sharpening and thresholding, build a 30-image "hard plates" set.
2. **Two-line and non-standard plates** (and foreign plates in the dataset) do not fit the Turkish pattern. → handle two-line layout, mark foreign plates as "unknown format" instead of forcing a fix.
3. **Plate crop edges** (frame, TR band, stickers) add extra characters. → tune crop padding with Doğukan, keep the "drop one extra character" rule only when the pattern then fits.

## Progress (Weeks 5–6)
- Vision 1 (small plates): more Turkish plates + Open Images hard cases + augmentation → `models/week5_data_and_retrain.ipynb`
- Builder 1 (blurry/dark): sharpening, CLAHE, thresholding as fallback → `ocr/week5_hard_plates.ipynb`
- Builder 2 (two-line plates): reader joins rows top to bottom; character datasets include two-line plates for testing
