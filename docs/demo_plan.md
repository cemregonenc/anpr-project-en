# MVP Demo Plan (10 minutes)

## Slide 1 – Problem and pipeline (Cemre, 1.5 min)
- Goal: upload an image → each vehicle, its type, its plate text, saved.
- Pipeline: Find vehicle (YOLOv8n COCO) → Type (cls_v1) → Find plate (plate_v2b) → Read plate (PaddleOCR + adaptive threshold) → Clean text + Turkish pattern → Save & show. Video: tracking (ByteTrack) + plate voting, each car saved once.

## Slide 2 – Models and numbers (Doğukan, 2 min)
| Part | Model | Result |
|---|---|---|
| Plate detector | plate_v2b – YOLOv8n, Turkish sets + hard cases, augmentation | mAP50 **0.930** merged test (v1: 0.875) · **0.777** hard test (v1: 0.699) |
| Vehicle type | cls_v1 – YOLOv8n-cls | top-1 0.937 on validation, but **16/35 (46%)** on 10 real Turkish street photos |
| OCR tool | PaddleOCR vs EasyOCR | 40/50 (80%) vs 12/50 (24%) |
| OCR + cleanup | find plate inside longer text + Turkish pattern + adaptive threshold | **93%** (100 plates), hard-30: 4 → 14 |
| 10 new photos | whole app | plates **10/13** read correctly, **0 wrong**; types 16/35 |
| Video (3 clips, 66 s) | tracking + voting | **0 duplicate plates**; over-counts cars without a plate (42 vs ~22) |
- One good and one bad example: good = mvp_test_09 (all 3 plates correct), bad = mvp_test_03 (Tofaş + taxi → truck). Annotated images: Drive `ANPR/results/week4_mvp/`.

## Slide 3 – What fails and Phase 2 plan (both, 1.5 min)
- 3 failures each from `docs/phase2_todo.md`.
- Phase 2 status: mAP ≥ 0.75 ✅ (0.777 hard / 0.930 merged), OCR ≥ 80% ✅ (93%), video with no duplicates ✅. Next: Turkish car crops for the type model, database search (Week 7).

## Live demo (Cemre drives, Doğukan explains, 4 min)
1. `streamlit run app/app.py`
2. Upload a clear daytime photo → point at boxes, type, plate text, table.
3. Upload a hard photo (night / angle) → show what goes wrong honestly.
4. Download CSV, open History.

## Questions (1 min)

**Before the meeting:** test the demo laptop once; keep 3 backup photos and screenshots in case the live run fails.
