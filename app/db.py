"""Results database (Week 7, Builder) - SQLite, one file: app/results.db

Table `detections`: one row per vehicle (image) or per tracked car (video)
    id, time, source (image/video/camera), media (file name), track_id,
    vehicle (type), plate, plate_valid, confidence, type_confidence, ocr_confidence,
    snapshot (path of a small jpg of the vehicle), watch_hit, uid (unique key)

Each car is saved once: uid = video|<file>|<plate> for a read plate, video|<file>|track<id>
otherwise, and image|<file>|<n> for photos - saving the same file again adds nothing.

Table `watchlist`: plates to look out for (alert in the app when one appears).
"""
import os
import sqlite3
from datetime import datetime

import cv2
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(HERE, "results.db")
SNAP_DIR = os.path.join(HERE, "snapshots")

SCHEMA = """
CREATE TABLE IF NOT EXISTS detections (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    time TEXT, source TEXT, media TEXT, track_id INTEGER,
    vehicle TEXT, plate TEXT, plate_valid INTEGER,
    confidence REAL, type_confidence REAL, ocr_confidence REAL,
    snapshot TEXT, watch_hit INTEGER DEFAULT 0, uid TEXT UNIQUE);
CREATE INDEX IF NOT EXISTS idx_plate ON detections(plate);
CREATE INDEX IF NOT EXISTS idx_vehicle ON detections(vehicle);
CREATE TABLE IF NOT EXISTS watchlist (plate TEXT PRIMARY KEY, added TEXT);
"""


def norm(plate):
    return "".join(str(plate or "").upper().split())


def connect(db_path=DB_PATH):
    con = sqlite3.connect(db_path)
    cols = [r[1] for r in con.execute("PRAGMA table_info(detections)")]
    if cols and "source" not in cols:          # table from the Week 4 app -> keep it, start a new one
        con.execute("ALTER TABLE detections RENAME TO detections_week4")
    con.executescript(SCHEMA)
    return con


def _write_snapshot(img_bgr, name, snap_dir=SNAP_DIR):
    if img_bgr is None or getattr(img_bgr, "size", 0) == 0:
        return None
    os.makedirs(snap_dir, exist_ok=True)
    h, w = img_bgr.shape[:2]
    s = 320 / max(h, w)
    if s < 1:
        img_bgr = cv2.resize(img_bgr, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    path = os.path.join(snap_dir, name + ".jpg")
    cv2.imwrite(path, img_bgr, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return path


def save(source, media, rows, snapshots=None, db_path=DB_PATH, snap_dir=SNAP_DIR):
    """rows: result dicts from the pipeline (image) or VideoANPR (video).
    snapshots: list of BGR images, same order as rows (or None).
    Returns (number of new rows, list of watch-list plates that were seen)."""
    snapshots = snapshots or [None] * len(rows)
    watch = set(get_watchlist(db_path))
    now = datetime.now()
    added, hits = 0, []
    with connect(db_path) as con:
        for i, (r, snap) in enumerate(zip(rows, snapshots)):
            plate, valid = r.get("plate"), r.get("plate_valid")
            if source == "video":
                uid = f"video|{media}|{norm(plate)}" if valid else f"video|{media}|track{r.get('track_id')}"
            else:
                uid = f"{source}|{media}|{i}"
            hit = int(bool(plate) and norm(plate) in watch)
            cur = con.execute(
                """INSERT OR IGNORE INTO detections (time, source, media, track_id, vehicle, plate, plate_valid,
                   confidence, type_confidence, ocr_confidence, watch_hit, uid) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
                (now.strftime("%Y-%m-%d %H:%M:%S"), source, media, r.get("track_id"), r.get("vehicle"), plate,
                 None if valid is None else int(valid), r.get("confidence"), r.get("type_confidence"),
                 r.get("ocr_confidence"), hit, uid))
            if cur.rowcount:
                added += 1
                path = _write_snapshot(snap, f"{now:%Y%m%d_%H%M%S}_{cur.lastrowid}", snap_dir)
                if path:
                    con.execute("UPDATE detections SET snapshot=? WHERE id=?", (path, cur.lastrowid))
            if hit:
                hits.append(plate)
    return added, hits


def search(plate="", vehicles=(), sources=(), watch_only=False, limit=500, db_path=DB_PATH):
    q, args = "SELECT * FROM detections WHERE 1=1", []
    if plate:
        q += " AND REPLACE(UPPER(plate), ' ', '') LIKE ?"
        args.append(f"%{norm(plate)}%")
    if vehicles:
        q += f" AND vehicle IN ({','.join('?' * len(vehicles))})"
        args += list(vehicles)
    if sources:
        q += f" AND source IN ({','.join('?' * len(sources))})"
        args += list(sources)
    if watch_only:
        q += " AND watch_hit = 1"
    q += " ORDER BY id DESC LIMIT ?"
    args.append(int(limit))
    with connect(db_path) as con:
        return pd.read_sql_query(q, con, params=args)


def vehicle_types(db_path=DB_PATH):
    with connect(db_path) as con:
        return [r[0] for r in con.execute("SELECT DISTINCT vehicle FROM detections WHERE vehicle IS NOT NULL ORDER BY 1")]


def get_watchlist(db_path=DB_PATH):
    with connect(db_path) as con:
        return [r[0] for r in con.execute("SELECT plate FROM watchlist ORDER BY plate")]


def set_watchlist(plates, db_path=DB_PATH):
    plates = sorted({norm(p) for p in plates if norm(p)})
    with connect(db_path) as con:
        con.execute("DELETE FROM watchlist")
        con.executemany("INSERT INTO watchlist (plate, added) VALUES (?, ?)",
                        [(p, datetime.now().isoformat(timespec="seconds")) for p in plates])
    return plates
