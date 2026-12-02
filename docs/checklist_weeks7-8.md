# Weeks 7–8 Checklist

Legend: [x] done · [ ] still to do

## Week 7 – Full app + database
**Doğukan Yeni – Vision**
- [x] Speed test script: `models/benchmark_fps.py` (ms per step, images per second, video FPS, plate model comparison)
- [x] Run it on the demo laptop and on Colab GPU → `docs/final_results.md` section 2
- [x] Final model: plate_v2b (`plate_best.pt`) + cls_v1 (`cls_best.pt`) – see `docs/final_results.md`
- [x] Help Cemre test every app feature (image, camera, video, history, watch list)

**Cemre Gönenç – Builder**
- [x] SQLite table with id, plate, vehicle type, time, confidence, **snapshot image** (`app/db.py`, snapshots in `app/snapshots/`)
- [x] Video upload (Week 6) + **camera** photo (webcam)
- [x] History page: search by plate, filter by type and source, CSV export
- [x] Optional: **watch list** – alert when a chosen plate appears
- [x] Tests: `app/test_db.py`

**Done when:** upload a video, results are saved, and you can search them later.

## Week 8 – Test, document, present
**Doğukan Yeni – Vision**
- [x] Final tests: accuracy table, 5 failures with reasons → `docs/final_results.md` (FPS columns to fill)
- [ ] Write Dataset and Model sections of the report (draft ready – review and edit)

**Cemre Gönenç – Builder**
- [x] README: how to install and run
- [ ] Write OCR and App sections of the report (draft ready – review and edit)

**Both**
- [ ] Record a 3-minute demo video → script in `docs/demo_video_script.md`
- [ ] 8–10 slides: problem, data, how it works, results, limitations, future work
