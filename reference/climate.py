"""Builds range's climate grids from CHELSA v2.1 bioclim (CC0).

Writes data/climate/manifest.json and one int16 file per scenario: variable-major,
6 x 312 x 510, row 0 at latitude 72, value = round((x - offset) / scale), sea = -32768.
Land is Natural Earth 1:10m land (public domain), a cell counting as land when at least half
of it is. CHELSA has no overviews, so each 30-arc-second window is read whole and averaged
down to 10 arc-minutes (20 x 20 pixels).

Run (downloads about 3.5 GB, one file at a time): nice uv run -p 3.12 --with rasterio --with fiona --with numpy python reference/climate.py
"""
import json
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

import fiona
import numpy as np
import rasterio
from rasterio.features import rasterize
from rasterio.transform import from_origin
from rasterio.windows import from_bounds

LON0, LAT0, LON1, LAT1 = -25.0, 20.0, 60.0, 72.0
CELL = 1 / 6
COLS, ROWS = 510, 312
F = 20  # CHELSA pixels per grid cell along each axis
VARS = ["bio1", "bio5", "bio6", "bio12", "bio15", "bio17"]
BASE = "https://os.zhdk.cloud.switch.ch/chelsav2/GLOBAL/climatologies"
SCEN = [
    ("now", "1981–2010", None, None),
    ("2041-2070_ssp126", "2041–2070, SSP1-2.6", "2041-2070", "ssp126"),
    ("2041-2070_ssp370", "2041–2070, SSP3-7.0", "2041-2070", "ssp370"),
    ("2071-2100_ssp126", "2071–2100, SSP1-2.6", "2071-2100", "ssp126"),
    ("2071-2100_ssp370", "2071–2100, SSP3-7.0", "2071-2100", "ssp370"),
]
OUT = Path(__file__).resolve().parents[3] / "public" / "range" / "climate"
MISSING = -32768


def url(var, period, ssp):
    if period is None:
        return f"{BASE}/1981-2010/bio/CHELSA_{var}_1981-2010_V.2.1.tif"
    return f"{BASE}/{period}/MPI-ESM1-2-HR/{ssp}/bio/CHELSA_{var}_{period}_mpi-esm1-2-hr_{ssp}_V.2.1.tif"


def land_mask():
    """Fraction of each cell that is land, from Natural Earth, as a boolean mask (>= 0.5)."""
    with tempfile.TemporaryDirectory() as d:
        z = Path(d) / "land.zip"
        urllib.request.urlretrieve("https://naciscdn.org/naturalearth/10m/physical/ne_10m_land.zip", z)
        zipfile.ZipFile(z).extractall(d)
        with fiona.open(Path(d) / "ne_10m_land.shp") as src:
            shapes = [f["geometry"] for f in src]
    k = 10  # supersample each cell 10 x 10
    t = from_origin(LON0, LAT1, CELL / k, CELL / k)
    fine = rasterize(shapes, out_shape=(ROWS * k, COLS * k), transform=t, fill=0, default_value=1, dtype="uint8")
    return fine.reshape(ROWS, k, COLS, k).mean((1, 3)) >= 0.5


def read_var(u):
    """CHELSA values averaged to the grid, in physical units. Ranged reads from CHELSA's server
    crawl, so each file is downloaded whole to a temporary file, read, and deleted."""
    out = np.empty((ROWS, COLS))
    with tempfile.NamedTemporaryFile(suffix=".tif") as tmp:
        urllib.request.urlretrieve(u, tmp.name)
        with rasterio.open(tmp.name) as s:
            scale, offset = s.scales[0], s.offsets[0]
            win = from_bounds(LON0, LAT0, LON1, LAT1, s.transform).round_offsets().round_lengths()
            r0, c0 = int(win.row_off), int(win.col_off)
            a = s.read(1, window=rasterio.windows.Window(c0, r0, COLS * F, ROWS * F)).astype(np.float64)
            out[:] = a.reshape(ROWS, F, COLS, F).mean((1, 3)) * scale + offset
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    land = land_mask()
    print("land cells", int(land.sum()), flush=True)
    grids = {}
    for key, label, period, ssp in SCEN:
        grids[key] = np.stack([read_var(url(v, period, ssp)) for v in VARS])
        print("read", key, flush=True)
    # One scale and offset per variable, from the range over all scenarios on land, to fit int16.
    allv = np.stack([g[:, land] for g in grids.values()])  # scen x var x cells
    lo, hi = allv.min((0, 2)), allv.max((0, 2))
    scale = np.maximum((hi - lo) / 60000, 1e-6)
    offset = (lo + hi) / 2
    for key, g in grids.items():
        q = np.round((g - offset[:, None, None]) / scale[:, None, None])
        q[:, ~land] = MISSING
        q.astype("<i2").tofile(OUT / f"{key}.bin")
    man = {
        "cols": COLS, "rows": ROWS, "lon0": LON0, "lat0": LAT1, "cell": CELL,
        "vars": VARS, "scale": scale.tolist(), "offset": offset.tolist(),
        "scenarios": [{"key": k, "label": lab} for k, lab, _, _ in SCEN],
        "source": "CHELSA v2.1 bioclim (Karger et al. 2017), CC0; GCM MPI-ESM1-2-HR; land from Natural Earth",
    }
    (OUT / "manifest.json").write_text(json.dumps(man, indent=1))
    print("done", file=sys.stderr)


if __name__ == "__main__":
    main()
