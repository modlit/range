"""Reference results from elapid 1.0.4 for range's Rust tests.

Writes src/fixtures/:
  background.u32           10,000 land cells (row*510+col), numpy default_rng(0)
  {key}.cells.u32          presence cells from GBIF density tiles, snapped to the grid, land only
  {key}.pred_now.f32       elapid cloglog prediction at every 4th land cell (land cells in index order)
  {key}.pred_fut.f32       the same for 2071-2100 SSP3-7.0
  {key}.json               beta, alpha, entropy, regularization, lambdas, chosen lambda index,
                           held-out block ids and the block-CV AUC
  features_rows.u32        rows of the imicola presence+background matrix kept for the feature test
  features_sample.f64      elapid MaxentFeatureTransformer output at those rows (fitted on all rows)
  features_meta.json       feature labels in order
Only grid-cell indices are kept from GBIF, never records.

elapid fits with glmnet only when the python `glmnet` package imports; otherwise it silently
falls back to scikit-learn. glmnet needs building from source on Python 3.11:
  uv venv -p 3.11 venv311 && VIRTUAL_ENV=venv311 uv pip install "numpy<2" "setuptools<60" wheel
  VIRTUAL_ENV=venv311 uv pip install --no-build-isolation glmnet
  VIRTUAL_ENV=venv311 uv pip install elapid==1.0.4 requests mapbox-vector-tile scikit-learn
Run: nice venv311/bin/python reference/ref.py
"""
import json
import time
from pathlib import Path

import elapid
import mapbox_vector_tile as mvt
import numpy as np
import requests
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
CLIM = HERE.parents[2] / "public" / "range" / "climate"
FIX = HERE.parent / "src" / "fixtures"
SPECIES = {"imicola": 1632059, "beech": 2882316, "oak": 2878688, "chestnut": 5333294,
           "holmoak": 2879098, "spruce": 5284884, "scotspine": 5285637}
Z, XS, YS = 4, range(13, 22), range(1, 7)
BLOCK = 30


def climate(key, m):
    raw = np.fromfile(CLIM / f"{key}.bin", dtype="<i2").reshape(len(m["vars"]), m["rows"] * m["cols"])
    out = raw.astype(np.float64) * np.array(m["scale"])[:, None] + np.array(m["offset"])[:, None]
    out[:, raw[0] == -32768] = np.nan
    return out.T  # cells x vars


def presence_cells(key, m, land):
    W = 180 / 2 ** Z
    cells = set()
    for x in XS:
        for y in YS:
            u = f"https://api.gbif.org/v2/map/occurrence/density/{Z}/{x}/{y}.mvt?srs=EPSG:4326&taxonKey={key}&bin=square&squareSize=8"
            r = requests.get(u, timeout=60, headers={"User-Agent": "modlit-range-reference"})
            if r.status_code != 200 or not r.content:
                continue
            for layer in mvt.decode(r.content).values():
                ext = layer.get("extent", 4096)
                for f in layer["features"]:
                    ring = f["geometry"]["coordinates"][0][:-1]
                    cx = sum(p[0] for p in ring) / len(ring); cy = sum(p[1] for p in ring) / len(ring)
                    lon = -180 + (x + cx / ext) * W; lat = 90 - (y + 1 - cy / ext) * W
                    rr = int((m["lat0"] - lat) / m["cell"]); cc = int((lon - m["lon0"]) / m["cell"])
                    if 0 <= rr < m["rows"] and 0 <= cc < m["cols"] and land[rr * m["cols"] + cc]:
                        cells.add(rr * m["cols"] + cc)
            time.sleep(0.05)
    return np.array(sorted(cells), dtype=np.uint32)


def main():
    FIX.mkdir(parents=True, exist_ok=True)
    m = json.loads((CLIM / "manifest.json").read_text())
    now, fut = climate("now", m), climate("2071-2100_ssp370", m)
    land = np.all(np.isfinite(now), 1)
    land_idx = np.nonzero(land)[0]
    bg = np.sort(np.random.default_rng(0).choice(land_idx, 10000, replace=False)).astype(np.uint32)
    bg.tofile(FIX / "background.u32")
    sub = land_idx[::4]
    for name, key in SPECIES.items():
        cells = presence_cells(key, m, land)
        cells.tofile(FIX / f"{name}.cells.u32")
        x = np.r_[now[cells], now[bg]]
        y = np.r_[np.ones(len(cells)), np.zeros(len(bg))]
        model = elapid.MaxentModel(random_state=0)
        model.fit(x, y)
        assert not model.use_sklearn and model.regularization_ is not None, "elapid fell back to sklearn; install glmnet"
        model.predict(now[sub]).astype("<f4").tofile(FIX / f"{name}.pred_now.f32")
        model.predict(fut[sub]).astype("<f4").tofile(FIX / f"{name}.pred_fut.f32")
        # Block cross-validation: 5-degree blocks, a quarter of them held out (seeded), refit on the rest.
        cols = m["cols"]
        blk = lambda c: (c // cols // BLOCK) * 1000 + (c % cols) // BLOCK
        pb, bb = np.array([blk(c) for c in cells]), np.array([blk(c) for c in bg])
        ub = np.unique(np.r_[pb, bb])
        test = np.sort(np.random.default_rng(1).choice(ub, len(ub) // 4, replace=False))
        pt, bt = np.isin(pb, test), np.isin(bb, test)
        cv = elapid.MaxentModel(random_state=0)
        cv.fit(np.r_[now[cells[~pt]], now[bg[~bt]]], np.r_[np.ones((~pt).sum()), np.zeros((~bt).sum())])
        s = cv.predict(np.r_[now[cells[pt]], now[bg[bt]]])
        auc = float(roc_auc_score(np.r_[np.ones(pt.sum()), np.zeros(bt.sum())], s)) if pt.sum() >= 5 else None
        info = {
            "cells": int(len(cells)), "beta": model.beta_scores_.tolist(), "alpha": float(model.alpha_),
            "entropy": float(model.entropy_), "regularization": model.regularization_.tolist(),
            "lambdas": model.lambdas_.tolist(), "lambda_index": int(model.estimator.lambda_max_inx_),
            "test_blocks": test.tolist(), "block_auc": auc,
        }
        (FIX / f"{name}.json").write_text(json.dumps(info))
        print(name, len(cells), "cells, block AUC", auc, flush=True)
        if name == "imicola":
            t = elapid.MaxentFeatureTransformer()
            t.fit(x)
            rows = np.r_[np.arange(0, len(cells), 2), len(cells) + np.arange(0, len(bg), 40)].astype(np.uint32)
            rows.tofile(FIX / "features_rows.u32")
            t.transform(x[rows]).astype("<f8").tofile(FIX / "features_sample.f64")
            (FIX / "features_meta.json").write_text(json.dumps({"labels": t.feature_names_}))


if __name__ == "__main__":
    main()
