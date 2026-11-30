# ANPR – Number Plate Recognition & Vehicle Classification

Upload a street photo, a webcam picture or a traffic video. The app finds every vehicle, names its type
(car, SUV, van, truck, bus, motorbike), finds the number plate, reads the Turkish plate text, and saves
each vehicle once to a searchable database.

**Pipeline:** find vehicles (YOLOv8n, COCO) → vehicle type (cls_v1, YOLOv8n-cls) → find plate (plate_v2b, YOLOv8n)
→ read plate (PaddleOCR + adaptive threshold) → find the plate inside the text + Turkish format check → save & show.
Video: ByteTrack tracking every Nth frame + plate voting over frames.

## Results

| | Result |
|---|---|
| Plate detector (plate_v2b) | mAP50 **0.930** merged test · **0.777** hard test · 72/74 crops on new photos are real plates |
| Plate reading | **93%** on 300 Turkish plates · 69% on small real crops · 0 fake readings on unreadable plates |
| Whole app, 10 new photos | plates **10/13** read, **0 wrong** · vehicle types 16/35 |
| Video (3 clips, 4K) | **0 duplicate plates** |

Full tables, speed and the 5 main failures: [`docs/final_results.md`](docs/final_results.md) · every run: [`docs/experiments.md`](docs/experiments.md)

## Install (macOS / Linux, Python 3.11)

```bash
git clone https://github.com/cemregonenc/anpr-project-en.git
cd anpr-project-en
conda create -n anpr python=3.11 -y && conda activate anpr     # or: python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

**Model weights** are not on GitHub (too big). Copy them from the shared Google Drive folder `ANPR/models/` into `models/`:

| File | What |
|---|---|
| `models/plate_best.pt` | plate detector (plate_v2b) |
| `models/cls_best.pt` | vehicle-type classifier (cls_v1) |

The vehicle detector (`yolov8n.pt`) and the PaddleOCR models download automatically on first use (internet needed once).
Without the two `.pt` files the app still runs, but finds no plates and only knows car / bus / truck / motorbike.

## Run

```bash
streamlit run app/app.py
```
Opens `http://localhost:8501`:

| Tab | What it does |
|---|---|
| **Image** | upload a photo (or switch on **Camera**) → boxes, vehicle type, plate, confidence |
| **Video** | upload a video → **Analyse video** → annotated video, one row per car, plate voting |
| **History** | everything saved, with a snapshot of each vehicle; search by plate, filter by type/source, export CSV |

Sidebar: **Confidence** (higher = fewer but surer boxes), **Video frame step** (3 for 25–30 fps, 6 for 50–60 fps),
**Watch list** (plates that raise an alert when seen), model status.

Command line:
```bash
python app/pipeline.py photo.jpg                          # image → JSON
python app/video_pipeline.py traffic.mp4 annotated.mp4    # video → JSON + annotated video
python models/benchmark_fps.py --images photos/ --video traffic.mp4   # speed test
```

## Tests

```bash
python ocr/test_plate_text.py && python ocr/test_week5.py && python ocr/test_week6.py && python app/test_db.py
```

## Project structure

| Folder | Contents |
|---|---|
| `app/` | `app.py` (Streamlit), `pipeline.py` (image), `video_pipeline.py` + `bytetrack_anpr.yaml` (video), `db.py` (SQLite), Colab test notebooks |
| `ocr/` | `plate_reader.py` (PaddleOCR + cleanup), `plate_text.py` (Turkish format, fixes), `plate_vote.py` (video voting), notebooks for Weeks 2, 3, 5 |
| `models/` | `crop_plates.py`, `merge_datasets.py`, `benchmark_fps.py`, training / data notebooks (`*.pt` live in Drive) |
| `data/` | 50 hand-checked plates (`data/plates/`), labels of 74 real auto-crops |
| `docs/` | results, experiments, weekly checklists, test logs, demo plan and script, data sources |

## Limitations

Vehicle type is weak on Turkish street cars (46% on new photos); small/blurred and motorbike plates are often
not read; in video, cars without a readable plate can be counted twice. Details and next steps: `docs/final_results.md`, `docs/phase2_todo.md`.

## Team

| Name | Role | Responsibilities |
|---|---|---|
| Doğukan Yeni | Vision | Dataset, labelling, YOLO training, model testing, tracking, speed |
| Cemre Gönenç | Builder | OCR, text cleanup, pipeline, Streamlit app, database, video voting |

Tools: Python, Google Colab, Roboflow, YOLOv8 (Ultralytics), PaddleOCR, OpenCV, Streamlit, SQLite.
Data sources and licences: [`docs/data_sources.md`](docs/data_sources.md).
