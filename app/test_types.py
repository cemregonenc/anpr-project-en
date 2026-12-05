"""Tests for the vehicle-type rule in app/pipeline.py. Run: python app/test_types.py"""
import os, sys
sys.path.insert(0, os.path.dirname(__file__))
from pipeline import ALLOWED_TYPES, pick_type, touches_edge

NAMES = {0: "bus", 1: "car", 2: "motorbike", 3: "suv", 4: "truck", 5: "van"}  # cls_v1 order


def probs(**p):
    return [p.get(NAMES[i], 0.0) for i in range(len(NAMES))]


def test_car_cannot_become_truck():
    # mvp_test_03: COCO says car (Tofas), classifier says truck
    t, c = pick_type("car", NAMES, probs(truck=0.6, van=0.25, car=0.15))
    assert t == "van" and abs(c - 0.25 / 0.40) < 1e-9, (t, c)


def test_car_split_into_car_suv_van():
    assert pick_type("car", NAMES, probs(suv=0.5, car=0.3, bus=0.2))[0] == "suv"
    assert pick_type("car", NAMES, probs(car=0.7, van=0.3))[0] == "car"


def test_truck_can_be_van_but_not_bus():
    assert pick_type("truck", NAMES, probs(bus=0.8, van=0.15, truck=0.05))[0] == "van"


def test_unknown_coco_name_uses_classifier():
    assert pick_type("tram", NAMES, probs(bus=0.9, car=0.1))[0] == "bus"


def test_classifier_without_allowed_names_keeps_coco():
    assert pick_type("car", {0: "a", 1: "b"}, [0.5, 0.5]) == ("car", None)


def test_touches_edge():
    shape = (480, 640, 3)
    assert touches_edge([0, 100, 200, 300], shape)          # left border
    assert touches_edge([100, 100, 639, 300], shape)        # right border
    assert touches_edge([100, 100, 200, 479], shape)        # bottom border
    assert not touches_edge([10, 10, 600, 400], shape)


def test_every_coco_class_has_options():
    for name in ("car", "truck", "bus", "motorbike"):
        assert ALLOWED_TYPES[name]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok ", name)
    print("all type tests passed")
