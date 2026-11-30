# Week 4 – Test on 10 never-seen images

Use photos that were **not** in Roboflow (take new ones or download new ones).
Run them through the app (`streamlit run app/app.py`) and fill one row per image.

| # | Image | Vehicles (true) | Vehicles found | Types correct | Plates (true) | Plates read correctly | Notes (night, angle, far, …) |
|---|---|---|---|---|---|---|---|
| 1 | mvp_test_01 (Galata, traffic) | ~9 | 9 | ~5 | 2 | 1 | Taxis → truck. Renault plate found but not read (small). |
| 2 | mvp_test_02 (red Murat 124, close) | 3 | 4 | 1 | 0 | 0 | Classic car → truck; one extra overlapping box. No visible plate. |
| 3 | mvp_test_03 (red Tofaş) | 2 | 2 | 0 | 1 | 1 | Tofaş and taxi → truck. |
| 4 | mvp_test_04 (orange Mini) | 1 | 1 | 1 | 1 | 0 | Plate found, not read (motion blur). |
| 5 | mvp_test_05 (green Ford Taunus) | 2 | 2 | 1 | 0 | 0 | Half-visible SUV at edge → bus. Plate blurred in source photo. |
| 6 | mvp_test_06 (black Murat 124, rear) | 2 | 3 | 1 | 1 | 1 | Classic car → van; small partial box at edge → truck. |
| 7 | mvp_test_07 (white Mercedes W123) | 3 | 3 | 1 | 0 | 0 | Estate car → van; partial car at edge → motorbike. Side view, no plate. |
| 8 | mvp_test_08 (blue VW Beetle) | 2 | 2 | 1 | 2 | 2 | Two-line plate read correctly. Light van → bus. |
| 9 | mvp_test_09 (Ankara, taxis + bus) | 6 | 6 | 3 | 3 | 3 | City bus → truck; sedan and taxi → van. All 3 plates correct. |
| 10 | mvp_test_10 (red VW Beetle, Balat) | 3 | 3 | 2 | 3 | 2 | Two-line motorbike plate not read. Minivan → suv (borderline). |
| **Total** | | **33** | **35** | **16 / 35** | **13** | **10 / 13** | |

**Summary:** vehicles found 35 / ~33 (2 extra boxes) · types correct 16 / 35 (46%) · plates read correctly 10 / 13 (77%) · wrong plate readings: 0
