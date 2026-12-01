"""Checks on the climate grids that climate.py writes to data/climate/."""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3] / "public" / "range" / "climate"
KEYS = ["now", "2041-2070_ssp126", "2041-2070_ssp370", "2071-2100_ssp126", "2071-2100_ssp370"]
MISSING = -32768


def manifest():
    return json.loads((ROOT / "manifest.json").read_text())


def load(key):
    m = manifest()
    raw = np.fromfile(ROOT / f"{key}.bin", dtype="<i2").reshape(len(m["vars"]), m["rows"], m["cols"])
    out = raw.astype(float) * np.array(m["scale"])[:, None, None] + np.array(m["offset"])[:, None, None]
    out[raw == MISSING] = np.nan
    return raw, out


def cell(lon, lat):
    m = manifest()
    return int((m["lat0"] - lat) / m["cell"]), int((lon - m["lon0"]) / m["cell"])


def test_shape_and_mask():
    m = manifest()
    assert (m["cols"], m["rows"]) == (510, 312)
    assert m["vars"] == ["bio1", "bio5", "bio6", "bio12", "bio15", "bio17"]
    for k in KEYS:
        assert (ROOT / f"{k}.bin").stat().st_size == 6 * 312 * 510 * 2
    _, now = load("now")
    land = np.all(np.isfinite(now), 0)
    assert 60_000 < land.sum() < 110_000


def test_known_cells():
    _, now = load("now")
    r, c = cell(-3.7, 40.4)  # Madrid
    assert 13 < now[0, r, c] < 16
    r2, c2 = cell(-3.2, 55.95)  # Edinburgh
    assert 7 < now[0, r2, c2] < 10
    assert 600 < now[3, r2, c2] < 1000  # the 18 km cell takes in the Pentland Hills
    for k in KEYS[1:]:
        _, fut = load(k)
        assert fut[0, r, c] > now[0, r, c], k


def test_round_trip():
    m = manifest()
    raw, val = load("now")
    r, c = cell(10.0, 50.0)
    for v in range(6):
        back = np.round((val[v, r, c] - m["offset"][v]) / m["scale"][v])
        assert back == raw[v, r, c]
