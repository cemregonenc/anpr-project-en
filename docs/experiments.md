# Experiments Log

Add one row for every training run. The final report will be written from this table.

| Date | Who | Model | Epochs | imgsz | mAP50 | Notes |
|---|---|---|---|---|---|---|
| 2026-10-23 | A | YOLOv8n (detect) | 50 | 640 | 0.80 | plate_v1. Plate detector, 1,100-image plate set. P=0.89, R=0.75, mAP50-95=0.44. Misses some small plates. |
| 2026-10-24 | A | YOLOv8n-cls | 30 | 224 | top1 = 0.937 | cls_v1. Vehicle type classifier, crops from vehicles.zip + suv.zip, max 1,500/class. Main confusion: car↔van. SUV from single source, possible shortcut learning. |
| 2026-10-27 | A | YOLOv8n (detect) | – | 640 | 0.818 | plate_v1 evaluated on test split (no training). P=0.895, R=0.729, mAP50-95=0.44. Consistent with val → no overfitting. Recall is the weak point. |
| 2026-11-25 | A | YOLOv8n (detect) | 50 | 640 | 0.572 | plate_v2_eskisiz: fine-tuned from plate_v1 on Turkish Roboflow sets + Open Images, WITHOUT old set. Old test 0.572 (v1: 0.815), hard test 0.766 (v1: 0.699). Forgetting on old data → rejected. |
| 2026-11-27 | A | YOLOv8n (detect) | 50 | 640 | 0.930 | plate_v2b: same as above + old 1,100-image set, augmentation on. Merged test 0.930 (v1: 0.875), old test 0.802 / R 0.746 (v1: 0.815 / 0.729), hard test 0.777 / R 0.718 (v1: 0.699 / 0.610). **Chosen → plate_best.pt.** Colab crashes: resumed at epoch 35 and 41. |

## OCR experiments (Builder)

| Date | Who | Tool / setting | Test set | Correct | Accuracy | Notes |
|---|---|---|---|---|---|---|
| 2026-10-28 | B | EasyOCR (raw) | 50 plates | 12/50 | 24.0% | Avg. similarity 78.4%, 2.9 s |
| 2026-10-28 | B | PaddleOCR (raw) | 50 plates | 40/50 | 80.0% | Avg. similarity 97.3%, 26.3 s. **Chosen tool.** |
