"""Paths shared by the scripts of this study; rendering and photos come from robot_height_views."""

import importlib.util
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
_s = importlib.util.spec_from_file_location("rh_common", HERE.parent / "robot_height_views/common.py")
rh = importlib.util.module_from_spec(_s)
_s.loader.exec_module(rh)
ROOT, RH, views, photo, load, nvs = rh.ROOT, rh.DATA, rh.views, rh.photo, rh.load, rh.nvs
DATA, OUT = ROOT / "data/geometry_pipeline", ROOT / "outputs/geometry_pipeline"
ROOMS = ("office_view2", "office1b", "apartment", "kitchen")
