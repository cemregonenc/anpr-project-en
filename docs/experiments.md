# Experiments Log

Add one row for every training run. The final report will be written from this table.

| Date | Who | Model | Epochs | imgsz | mAP50 | Notes |
|---|---|---|---|---|---|---|
| 2026-10-23 | A | YOLOv8n (detect) | 50 | 640 | 0.80 | plate_v1. Plate detector, 1,100-image plate set. P=0.89, R=0.75, mAP50-95=0.44. Misses some small plates. |
| 2026-10-24 | A | YOLOv8n-cls | 30 | 224 | top1 = 0.937 | cls_v1. Vehicle type classifier, crops from vehicles.zip + suv.zip, max 1,500/class. Main confusion: car↔van. SUV from single source, possible shortcut learning. |
| 2026-10-27 | A | YOLOv8n (detect) | – | 640 | 0.818 | plate_v1 evaluated on test split (no training). P=0.895, R=0.729, mAP50-95=0.44. Consistent with val → no overfitting. Recall is the weak point. |
| 2026-11-25 | A | YOLOv8n (detect) | 50 | 640 | 0.572 | plate_v2_eskisiz: fine-tuned from plate_v1 on Turkish Roboflow sets + Open Images, WITHOUT old set. Old test 0.572 (v1: 0.815), hard test 0.766 (v1: 0.699). Forgetting on old data → rejected. |
| 2026-11-27 | A | YOLOv8n (detect) | 50 | 640 | 0.930 | plate_v2b: same as above + old 1,100-image set, augmentation on. Merged test 0.930 (v1: 0.875), old test 0.802 / R 0.746 (v1: 0.815 / 0.729), hard test 0.777 / R 0.718 (v1: 0.699 / 0.610). **Chosen → plate_best.pt.** Colab crashes: resumed at epoch 35 and 41. |
| 2026-11-30 | A | YOLOv8n (detect) | – | 640 | – | plate_v2b on 20 never-seen Pexels/phone images (day, night, dense traffic). 74 plates found. Night OK. Miss: motorbike plate (kutluer-erdal). Low-conf (<0.5) detections to be checked in auto_crops. |

## OCR experiments (Builder)

| Date | Who | Tool / setting | Test set | Correct | Accuracy | Notes |
|---|---|---|---|---|---|---|
| 2026-10-28 | B | EasyOCR (raw) | 50 plates | 12/50 | 24.0% | Avg. similarity 78.4%, 2.9 s |
| 2026-10-28 | B | PaddleOCR (raw) | 50 plates | 40/50 | 80.0% | Avg. similarity 97.3%, 26.3 s. **Chosen tool.** |
| 2026-11-29 | B | PaddleOCR + Week 3 fixes | 300 plates (plaka-cript) | 74/300 | 24.7% | Plates read correctly, but the TR band and dealer names on the frame were added to the text |
| 2026-11-29 | B | + find the plate inside longer text | 300 plates (plaka-cript) | ~274/300 | 91.3% | Searches 7–8 character pieces that fit the Turkish pattern. **Target 80% passed.** |
| 2026-11-29 | B | + sharpen | 100 plates / hard-30 | 92/100 | 92.0% | hard-30: 7/30 (23.3%) |
| 2026-11-29 | B | + CLAHE | 100 plates / hard-30 | 93/100 | 93.0% | hard-30: 10/30 (33.3%) |
| 2026-11-29 | B | **+ adaptive threshold** | 100 plates / hard-30 | 93/100 | **93.0%** | hard-30: **14/30 (46.7%)**, baseline 4/30. **Used in the app.** |
| 2026-11-29 | B | + fallback sharpen→CLAHE→adaptive | 100 plates / hard-30 | 93/100 | 93.0% | hard-30: 9/30 – stops at the first valid reading, which is sometimes wrong |
| 2026-11-30 | B | PaddleOCR + adaptive (app setting) | 49 readable **real auto-crops** from plate_v2b (74 crops, new street photos) | 34/49 | 69.4% | 6 wrong text, 9 no valid text. Detector precision 72/74 (2 lamps). Unreadable/partial crops: 0/23 got a fake plate. Lower than 93% on plaka-cript: real crops are small (often < 120 px wide) and tightly cut. |
