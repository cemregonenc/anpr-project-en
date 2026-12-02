# Final Results (Week 8)

All numbers come from `docs/experiments.md`, `docs/week4_test_log.md` and the Week 6 video test.

## 1. Accuracy

| Part | Test | Result |
|---|---|---|
| Plate detector (plate_v1 → **plate_v2b**) | merged test set | mAP50 0.875 → **0.930** |
| | hard test (Open Images: far, angled, blurry) | mAP50 0.699 → **0.777**, recall 0.610 → 0.718 |
| | 74 crops from 20 never-seen photos | **72/74** are real plates (97%) |
| Vehicle type (cls_v1) | validation split | top-1 **93.7%** |
| | 10 never-seen Turkish street photos | **16/35 (46%)** |
| OCR tool choice | 50 hand-checked plates | PaddleOCR **80%** vs EasyOCR 24% |
| OCR + cleanup (app setting) | 300 Turkish plates (character-labelled) | 24.7% → **91.3%** (find the plate inside longer text) |
| | 100 plates / hard-30 | **93%** / hard-30 4 → 14 (adaptive threshold) |
| | 49 readable real crops from the detector | **34/49 (69.4%)**; 0/23 fake readings on unreadable crops |
| Whole app | 10 never-seen photos | plates **10/13** read, **0 wrong readings** |
| Video | 3 Turkish traffic videos, 66 s, 4K | **0 duplicate plates**; 32 valid plates (6 checked, all correct); 87 rows vs ~63 real cars |

## 2. Speed

Measured with `models/benchmark_fps.py` (ms per image).

| Step | MacBook Air (Apple arm64, CPU) | Windows laptop (AMD64 CPU, 8 cores) | Colab T4 GPU |
|---|---|---|---|
| Find vehicles (YOLOv8n) | 53 | 317 | |
| Vehicle type (cls_v1, per photo) | 47 | 135 | |
| Find plates (plate_v2b) | 53 | 306 | |
| Read plates (PaddleOCR, per photo) | 448 | 1589 | |
| **Total / images per second** | **600 ms / 1.67** | **2347 ms / 0.43** | |
| Video (traffic2.mp4, 18 s, frame step 3) | | 153 frames in 258 s = 0.6 processed FPS (0.07x real time), 25 cars | |

MacBook: 12 photos with 19 plates. Windows: 10 photos (test_images_week4) with 13 plates. OCR is ~70% of the time on both machines.

## 3. Five failures and why

| # | Failure | Example | Why |
|---|---|---|---|
| 1 | **Vehicle type is often wrong on Turkish streets** (46% vs 93.7% on validation) | mvp_test_03: Tofaş and taxi → truck; mvp_test_07: Mercedes W123 estate → van | Training crops come mostly from South Asian traffic; classic Turkish cars, yellow taxis and minibuses are not in the data. SUVs come from one source. |
| 2 | **Small or blurred plates are not read** (69% on real crops vs 93% on the test set) | mvp_test_01: small Renault plate far away; mvp_test_04: Mini in motion | Real crops are often under 120 px wide and tightly cut; OCR needs bigger, sharper text. |
| 3 | **Motorbike plates** – missed or not read | 20-image test: visible motorbike plate missed; mvp_test_10: two-line motorbike plate found but not read | Few motorbike plates in the plate data; the plate is small and square, so each of the two rows is tiny. |
| 4 | **Cars without a readable plate are counted more than once in video** (42 rows vs ~22 cars in traffic.mp4) | A truck passes in front of a car → the track breaks and starts again with a new id | Tracks are merged only by plate text; distant cars far away are also tracked. |
| 5 | **Detector mistakes at the edges** | 2/74 crops were lamps (headlight, brake light); half-visible cars at the image edge get random types (bus, motorbike) | Bright rectangular lamps look like plates at low confidence; the type classifier only sees part of the car. |

**What we did about them:** #2 → adaptive threshold (hard-30 4 → 14) and finding the plate inside longer text;
#4 → tuned ByteTrack (fewer split tracks) and plate voting (0 duplicate plates). #1, #3, #5 → Phase 2 / future work.
