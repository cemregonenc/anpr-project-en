"""ANPR app (Week 4 MVP + Week 6 video + Week 7 database, Builder).

Run:   streamlit run app/app.py
Image tab: upload a photo -> boxes drawn on the image -> table of vehicle type + plate text.
Video tab: upload a traffic video -> one row per car (tracked), plate chosen by voting.
Camera: take a photo with the webcam. History: search by plate, filter by type/source, export CSV.
Results are saved to app/results.db (app/db.py) with a snapshot of each vehicle; each car is saved once.
Watch list: plates entered in the sidebar raise an alert when they appear.
"""
import os
import sqlite3
import sys
import tempfile
from datetime import datetime

import cv2
import numpy as np
import pandas as pd
import streamlit as st

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

VEHICLE_COLOR = (228, 230, 232)  # soft white (BGR)
PLATE_COLOR = (106, 169, 200)    # champagne gold #C8A96A (BGR)


# ---------- drawing -----------------------------------------------------------
def _label(img, text, x, y, color, scale=None):
    scale = scale or max(0.5, min(1.2, img.shape[1] / 1600))
    th_px = max(1, int(scale * 2))
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, scale, th_px)
    y = max(y, th + 10)
    x = max(0, min(x, img.shape[1] - tw - 10))
    cv2.rectangle(img, (x, y - th - 10), (x + tw + 10, y), color, -1)
    cv2.putText(img, text, (x + 5, y - 5), cv2.FONT_HERSHEY_DUPLEX, scale, (18, 18, 20), th_px, cv2.LINE_AA)


def draw_results(img, results):
    out = img.copy()
    lw = max(1, img.shape[1] // 700)
    overlay = out.copy()
    for r in results:                      # light tint inside plate boxes
        if r.get("plate_box"):
            x1, y1, x2, y2 = r["plate_box"]
            cv2.rectangle(overlay, (x1, y1), (x2, y2), PLATE_COLOR, -1)
    out = cv2.addWeighted(overlay, 0.18, out, 0.82, 0)
    for r in results:
        if r.get("vehicle_box"):
            x1, y1, x2, y2 = r["vehicle_box"]
            cv2.rectangle(out, (x1, y1), (x2, y2), VEHICLE_COLOR, lw, cv2.LINE_AA)
            conf = f" {r['confidence']:.2f}" if r.get("confidence") is not None else ""
            _label(out, f"{r['vehicle']}{conf}", x1, y1, VEHICLE_COLOR)
        if r.get("plate_box"):
            x1, y1, x2, y2 = r["plate_box"]
            cv2.rectangle(out, (x1, y1), (x2, y2), PLATE_COLOR, lw, cv2.LINE_AA)
            _label(out, r["plate"] or "plate ?", x1, y2 + int(30 * max(0.5, min(1.2, img.shape[1] / 1600))) + 8, PLATE_COLOR)
    return out


# ---------- database (app/db.py) ---------------------------------------------
import db  # noqa: E402

# kept for the Week 4 notebook
def save_results(image_name, results, db_path=db.DB_PATH):
    return db.save("image", image_name, results, None, db_path)


# ---------- look & feel -------------------------------------------------------
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600&family=JetBrains+Mono:wght@500;700&display=swap');
html, body, [class*="css"], .stMarkdown, .stText, label, button, input {font-family: 'Inter', sans-serif !important;}
#MainMenu, footer, header [data-testid="stToolbar"] {visibility: hidden;}
.block-container {padding-top: 2.2rem; max-width: 1320px;}
section[data-testid="stSidebar"] {border-right: 1px solid #1E1E22;}
.brand {display: flex; align-items: baseline; gap: 14px; padding-bottom: 18px; margin-bottom: 8px;
        border-bottom: 1px solid #1E1E22;}
.brand .name {font-size: 1.35rem; font-weight: 600; letter-spacing: .32em; color: #F2F0EB;}
.brand .dot {width: 6px; height: 6px; border-radius: 50%; background: #C8A96A; display: inline-block; transform: translateY(-3px);}
.brand .sub {font-size: .82rem; color: #7A7873; letter-spacing: .04em;}
.kpi {border: 1px solid #1E1E22; border-radius: 10px; padding: 16px 18px; background: #0F0F11;}
.kpi .l {font-size: .68rem; color: #7A7873; letter-spacing: .18em; text-transform: uppercase;}
.kpi .v {font-size: 1.9rem; font-weight: 300; color: #F2F0EB; margin-top: 2px;}
.kpi .v small {font-size: .8rem; color: #7A7873; font-weight: 400; margin-left: 6px;}
.item {border-top: 1px solid #1E1E22; padding: 14px 0;}
.t {font-size: .7rem; color: #7A7873; letter-spacing: .18em; text-transform: uppercase;}
.meta {font-size: .78rem; color: #7A7873; margin-top: 8px;}
.meta b {color: #C9C6BF; font-weight: 500;}
.plate {display: inline-flex; align-items: stretch; border-radius: 4px; overflow: hidden; margin-top: 8px;
        background: #F5F3EE; box-shadow: inset 0 0 0 1.5px #1A1A1A;}
.plate .tr {background: #1E3FA8; color: #fff; font: 600 .55rem 'Inter'; padding: 0 5px 4px; display: flex; align-items: flex-end;}
.plate .txt {font: 700 1.25rem 'JetBrains Mono', monospace; color: #121212; letter-spacing: .08em; padding: 4px 12px;}
.plate.none {background: transparent; box-shadow: inset 0 0 0 1px #2A2A2F;}
.plate.none .tr {background: #2A2A2F; color: #7A7873;}
.plate.none .txt {font: 400 .85rem 'Inter'; color: #7A7873; letter-spacing: .04em; padding: 7px 12px;}
.state {font-size: .7rem; letter-spacing: .14em; text-transform: uppercase; margin-left: 10px; color: #C8A96A;}
.state.off {color: #7A7873;}
.side-h {font-size: .68rem; color: #7A7873; letter-spacing: .2em; text-transform: uppercase; margin: 18px 0 6px;}
.model {display: flex; justify-content: space-between; font-size: .85rem; color: #C9C6BF; padding: 6px 0;}
.led {width: 7px; height: 7px; border-radius: 50%; display: inline-block; margin-top: 7px;}
.led.on {background: #C8A96A;} .led.off {background: #5A2A2A;}
.stTabs [data-baseweb="tab-list"] {gap: 28px; border-bottom: 1px solid #1E1E22;}
.stTabs button[data-baseweb="tab"] p {font-size: .74rem; letter-spacing: .2em; text-transform: uppercase; color: #7A7873;}
.stTabs button[aria-selected="true"] p {color: #F2F0EB;}
div[data-testid="stFileUploader"] section {background: #0F0F11; border: 1px dashed #2A2A2F; border-radius: 10px;}
.stButton > button {border-radius: 6px; letter-spacing: .08em;}
.alert {border: 1px solid #C8A96A; background: rgba(200,169,106,.08); color: #E9D9B3; border-radius: 8px;
        padding: 12px 16px; margin: 6px 0 14px; font-size: .9rem; letter-spacing: .02em;}
.alert b {font-family: 'JetBrains Mono', monospace; letter-spacing: .08em; color: #F2F0EB;}
</style>
"""


def plate_html(text, valid):
    if not text:
        return '<div class="plate none"><div class="tr">TR</div><div class="txt">not read</div></div>'
    state = '<span class="state">verified</span>' if valid else '<span class="state off">uncertain</span>'
    return f'<div class="plate"><div class="tr">TR</div><div class="txt">{text}</div></div>{state}'


def kpi(col, label, value, small=""):
    col.markdown(f'<div class="kpi"><div class="l">{label}</div><div class="v">{value}'
                 f'{f"<small>{small}</small>" if small else ""}</div></div>', unsafe_allow_html=True)


def pct(v):
    return "–" if v is None else f"{v:.0%}"


def crop(img, box, pad=0.04, rgb=True):
    if not box:
        return None
    h, w = img.shape[:2]
    x1, y1, x2, y2 = box
    dx, dy = int((x2 - x1) * pad), int((y2 - y1) * pad)
    c = img[max(0, y1 - dy):min(h, y2 + dy), max(0, x1 - dx):min(w, x2 + dx)]
    if not c.size:
        return None
    return cv2.cvtColor(c, cv2.COLOR_BGR2RGB) if rgb else c.copy()


# ---------- app ---------------------------------------------------------------
@st.cache_resource(show_spinner="Loading models…")
def get_pipeline():
    from pipeline import ANPRPipeline
    return ANPRPipeline()


def main():
    st.set_page_config(page_title="ANPR", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    st.markdown('<div class="brand"><span class="name">ANPR</span><span class="dot"></span>'
                '<span class="sub">Plate & vehicle recognition</span></div>', unsafe_allow_html=True)

    pipe = get_pipeline()
    with st.sidebar:
        st.markdown('<div class="side-h">Settings</div>', unsafe_allow_html=True)
        conf = st.slider("Confidence", 0.10, 0.90, 0.25, 0.05)
        stride = st.slider("Video frame step", 1, 10, 3, help="3 for 25–30 fps, 6 for 50–60 fps")
        save = st.toggle("Save results", value=True)
        st.markdown('<div class="side-h">Watch list</div>', unsafe_allow_html=True)
        wl = st.text_area("Watch list", "\n".join(db.get_watchlist()), height=90,
                          placeholder="One plate per line", label_visibility="collapsed")
        if st.button("Update", width="stretch"):
            st.toast(f"{len(db.set_watchlist(wl.splitlines()))} plates on the watch list")
        st.markdown('<div class="side-h">Models</div>', unsafe_allow_html=True)
        status = [("Vehicle", True), ("Type", pipe.type_model is not None),
                  ("Plate", pipe.plate_model is not None), ("OCR", pipe.reader is not None)]
        st.markdown("".join(f'<div class="model"><span>{n}</span><span class="led {"on" if ok else "off"}"></span></div>'
                            for n, ok in status), unsafe_allow_html=True)
        for w in pipe.warnings:
            st.caption(w)
    pipe.conf = conf

    tab_img, tab_vid, tab_hist = st.tabs(["Image", "Video", "History"])
    with tab_img:
        image_tab(pipe, conf, save)
    with tab_vid:
        video_tab(pipe, stride, save)
    with tab_hist:
        history_tab()


def watch_alert(plates):
    for p in dict.fromkeys(plates):
        st.markdown(f'<div class="alert">Watch list · <b>{p}</b> was seen</div>', unsafe_allow_html=True)


def store(source, media, rows, snaps, key):
    """Save once per upload; show the watch-list alert every time the result is shown."""
    if st.session_state.get(f"saved_{source}") != key:
        added, hits = db.save(source, media, rows, snaps)
        st.session_state[f"saved_{source}"] = key
        st.session_state[f"hits_{source}"] = hits
        if added:
            st.toast(f"Saved {added}")
    watch_alert(st.session_state.get(f"hits_{source}", []))


def image_tab(pipe, conf, save):
    use_cam = st.toggle("Camera", value=False)
    up = st.camera_input("Camera", label_visibility="collapsed") if use_cam else \
        st.file_uploader("Image", type=["jpg", "jpeg", "png"], key="image", label_visibility="collapsed")
    if up is None:
        return
    img = cv2.imdecode(np.frombuffer(up.getvalue(), np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        st.error("Could not read this image.")
        return
    import time
    t0 = time.time()
    with st.spinner("Analysing…"):
        results = pipe.run(img)
    secs = time.time() - t0

    if results and save:
        snaps = [crop(img, r.get("vehicle_box"), 0.02, rgb=False) if r.get("vehicle_box")
                 else crop(img, r.get("plate_box"), 0.6, rgb=False) for r in results]
        media = up.name if not use_cam else f"camera_{datetime.now():%H%M%S}"
        store("camera" if use_cam else "image", media, results, snaps, (up.file_id, conf))

    veh = [r for r in results if r["vehicle"] != "unknown"]
    plates = [r for r in results if r.get("plate_box")]
    read = [r for r in results if r["plate"] and r["plate_valid"]]
    c1, c2, c3, c4 = st.columns(4)
    kpi(c1, "Vehicles", len(veh))
    kpi(c2, "Plates", len(plates))
    kpi(c3, "Read", len(read), f"of {len(plates)}" if plates else "")
    kpi(c4, "Time", f"{secs:.1f}", "s")
    st.write("")

    left, right = st.columns([5, 3], gap="large")
    with left:
        st.image(cv2.cvtColor(draw_results(img, results), cv2.COLOR_BGR2RGB), width="stretch")
    with right:
        if not results:
            st.caption("Nothing found. Try a lower confidence.")
        for i, r in enumerate(results, 1):
            st.markdown('<div class="item"></div>', unsafe_allow_html=True)
            a, b = st.columns([2, 3])
            v_img = crop(img, r.get("vehicle_box")) if r.get("vehicle_box") else crop(img, r.get("plate_box"), 0.6)
            if v_img is not None:
                a.image(v_img, width="stretch")
            b.markdown(f'<div class="t">{i:02d} · {r["vehicle"]}</div>{plate_html(r["plate"], r["plate_valid"])}'
                       f'<div class="meta">detection <b>{pct(r["confidence"])}</b> · type <b>{pct(r["type_confidence"])}</b>'
                       f' · ocr <b>{pct(r["ocr_confidence"])}</b></div>', unsafe_allow_html=True)

    if results:
        table = pd.DataFrame(results)[["vehicle", "plate", "confidence", "plate_valid", "type_confidence", "ocr_confidence"]]
        with st.expander("Data"):
            st.dataframe(table, hide_index=True, width="stretch")
            st.download_button("Export CSV", table.to_csv(index=False), "results.csv", "text/csv")


def video_tab(pipe, stride, save):
    from video_pipeline import VideoANPR
    up = st.file_uploader("Video", type=["mp4", "mov", "avi", "mkv"], key="video", label_visibility="collapsed")
    if up is None:
        return
    key = (up.file_id, stride, pipe.conf)
    if st.button("Analyse video", type="primary") and st.session_state.get("video_key") != key:
        with tempfile.TemporaryDirectory() as tmp:
            src = os.path.join(tmp, up.name)
            with open(src, "wb") as f:
                f.write(up.getvalue())
            bar = st.progress(0.0)
            out_path = os.path.join(tmp, "annotated.mp4")
            import time
            t0 = time.time()
            rows = VideoANPR(pipe, stride=stride).process(
                src, out_video=out_path, progress=lambda p: bar.progress(p, text=f"{p:.0%}"))
            st.session_state["video_secs"] = time.time() - t0
            bar.empty()
            with open(out_path, "rb") as f:
                st.session_state["video_annotated"] = f.read()
        st.session_state.update(video_key=key, video_rows=rows)
    if st.session_state.get("video_key") != key:
        return

    rows = st.session_state["video_rows"]
    if rows and save:
        store("video", up.name, rows, [r.get("snapshot") for r in rows], key)
    with_plate = [r for r in rows if r["plate"] and r["plate_valid"]]
    c1, c2, c3, c4 = st.columns(4)
    kpi(c1, "Vehicles", len(rows))
    kpi(c2, "Plates", len(with_plate))
    kpi(c3, "Duplicates", len(with_plate) - len({r["plate"] for r in with_plate}))
    kpi(c4, "Time", f"{st.session_state.get('video_secs', 0):.0f}", "s")
    st.write("")

    left, right = st.columns([5, 3], gap="large")
    with left:
        st.video(st.session_state["video_annotated"])
    with right:
        if not with_plate:
            st.caption("No plate could be read in this video.")
        for r in sorted(with_plate, key=lambda r: r["first_seen_s"]):
            st.markdown(f'<div class="item"><div class="t">{r["first_seen_s"]:.1f}s · {r["vehicle"]}</div>'
                        f'{plate_html(r["plate"], True)}'
                        f'<div class="meta"><b>{r["votes"]}</b> of {r["readings"]} readings agree</div></div>',
                        unsafe_allow_html=True)

    table = pd.DataFrame(rows)[["track_id", "vehicle", "plate", "plate_valid", "votes", "readings",
                                "frames_seen", "first_seen_s", "last_seen_s"]] if rows else pd.DataFrame()
    with st.expander("Data"):
        if not table.empty:
            st.dataframe(table, hide_index=True, width="stretch")
        d1, d2 = st.columns(2)
        d1.download_button("Export CSV", table.to_csv(index=False), "video_results.csv", "text/csv")
        d2.download_button("Download video", st.session_state["video_annotated"], "annotated.mp4", "video/mp4")


def _thumb_uri(path):
    import base64
    if not path or not os.path.exists(path):
        return None
    with open(path, "rb") as f:
        return "data:image/jpeg;base64," + base64.b64encode(f.read()).decode()


def history_tab():
    a, b, c, d = st.columns([3, 2, 2, 1])
    q = a.text_input("Plate", placeholder="Search plate", label_visibility="collapsed")
    types = b.multiselect("Type", db.vehicle_types(), placeholder="All types", label_visibility="collapsed")
    sources = c.multiselect("Source", ["image", "camera", "video"], placeholder="All sources",
                            label_visibility="collapsed")
    watch_only = d.toggle("Watch")
    df = db.search(q, types, sources, watch_only)
    if df.empty:
        st.caption("No saved detections match.")
        return
    st.markdown(f'<div class="side-h">{len(df)} results</div>', unsafe_allow_html=True)
    view = df.assign(snapshot=df["snapshot"].map(_thumb_uri))[
        ["snapshot", "time", "source", "media", "vehicle", "plate", "plate_valid", "confidence", "watch_hit"]]
    st.dataframe(view, hide_index=True, width="stretch", row_height=64,
                 column_config={"snapshot": st.column_config.ImageColumn("", width="small"),
                                "plate_valid": st.column_config.CheckboxColumn("valid"),
                                "watch_hit": st.column_config.CheckboxColumn("watch"),
                                "confidence": st.column_config.NumberColumn(format="%.2f")})
    st.download_button("Export CSV", df.drop(columns=["uid"]).to_csv(index=False), "history.csv", "text/csv")


if __name__ == "__main__":
    main()
