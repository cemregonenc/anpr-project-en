"""Tests for app/db.py. Run: python app/test_db.py"""
import os, sqlite3, sys, tempfile
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import db


def _tmp():
    d = tempfile.mkdtemp()
    return os.path.join(d, "t.db"), os.path.join(d, "snaps")


def test_save_once_and_snapshot():
    p, s = _tmp()
    rows = [{"vehicle": "car", "plate": "34 BLM 021", "plate_valid": True, "confidence": .9},
            {"vehicle": "bus", "plate": None, "plate_valid": None, "confidence": .6}]
    snaps = [np.full((100, 200, 3), 128, np.uint8), None]
    assert db.save("image", "a.jpg", rows, snaps, p, s)[0] == 2
    assert db.save("image", "a.jpg", rows, snaps, p, s)[0] == 0          # same file again -> nothing new
    df = db.search(db_path=p)
    assert len(df) == 2 and os.path.exists(df[df.vehicle == "car"].snapshot.iloc[0])


def test_video_unique_by_plate():
    p, s = _tmp()
    rows = [{"track_id": 1, "vehicle": "car", "plate": "06 T 2514", "plate_valid": True},
            {"track_id": 9, "vehicle": "car", "plate": "06 T 2514", "plate_valid": True},   # same car, new track
            {"track_id": 4, "vehicle": "truck", "plate": None, "plate_valid": None}]
    assert db.save("video", "v.mp4", rows, None, p, s)[0] == 2


def test_search_filters():
    p, s = _tmp()
    db.save("image", "a.jpg", [{"vehicle": "car", "plate": "34 BLM 021", "plate_valid": True},
                               {"vehicle": "bus", "plate": "06 T 2514", "plate_valid": True}], None, p, s)
    assert list(db.search("34blm", db_path=p).plate) == ["34 BLM 021"]
    assert list(db.search(vehicles=["bus"], db_path=p).plate) == ["06 T 2514"]
    assert len(db.search(sources=["video"], db_path=p)) == 0
    assert db.vehicle_types(p) == ["bus", "car"]


def test_watchlist_hit():
    p, s = _tmp()
    assert db.set_watchlist(["34 blm 021", " ", "06T2514"], p) == ["06T2514", "34BLM021"]
    added, hits = db.save("image", "b.jpg", [{"vehicle": "car", "plate": "34 BLM 021", "plate_valid": True},
                                             {"vehicle": "car", "plate": "35 AB 123", "plate_valid": True}], None, p, s)
    assert hits == ["34 BLM 021"]
    assert list(db.search(watch_only=True, db_path=p).plate) == ["34 BLM 021"]


def test_old_week4_table_is_kept():
    p, s = _tmp()
    con = sqlite3.connect(p)
    con.execute("CREATE TABLE detections (id INTEGER PRIMARY KEY, time TEXT, image TEXT, vehicle TEXT, plate TEXT, confidence REAL, plate_valid INTEGER)")
    con.execute("INSERT INTO detections (image, vehicle) VALUES ('old.jpg', 'car')"); con.commit(); con.close()
    db.save("image", "new.jpg", [{"vehicle": "car", "plate": None}], None, p, s)
    con = sqlite3.connect(p)
    assert con.execute("SELECT COUNT(*) FROM detections_week4").fetchone()[0] == 1


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok", name)
