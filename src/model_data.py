"""Reconstruction des entrées à partir des découpages et transformations sauvegardés."""
import json
import joblib
import numpy as np
import pandas as pd
from PIL import Image
from numpy.lib.stride_tricks import sliding_window_view

from src import prep_airquality as aq, prep_beijing as bj
from src.utils import ROOT, SPLITS, MODELS

PREPROCESSORS = MODELS / "preprocessing"
PARAMS = json.loads((ROOT / "config" / "preparation.json").read_text(encoding="utf-8"))
SETS = ("train", "val", "test")


def time_manifest(filename, index):
    manifest = pd.read_csv(SPLITS / filename, parse_dates=["datetime"])
    assert pd.DatetimeIndex(manifest["datetime"]).equals(index), "Dates différentes du découpage sauvegardé"
    assert set(manifest["split"]) == set(SETS)
    assert manifest["usable"].isin([True, False]).all()
    return manifest


def air_data(split):
    assert split in SETS
    df = aq.load_air_quality()
    manifest = time_manifest("air_quality_split.csv", df.index)
    prep = joblib.load(PREPROCESSORS / "air_quality.joblib")
    features, target = prep["features"], prep["target"]
    assert features == PARAMS["air_quality"]["features"]
    mask = ((manifest["split"] == split) & manifest["usable"]).to_numpy()
    selected = df.loc[mask]
    assert selected[target].notna().all()
    X = prep["scaler"].transform(prep["imputer"].transform(selected[features]))
    y = selected[target].to_numpy(dtype=np.float32)
    assert np.isfinite(X).all() and np.isfinite(y).all()
    return X.astype(np.float32), y, selected.index


def trash_manifest(split):
    assert split in SETS
    manifest = pd.read_csv(SPLITS / "trashnet_split.csv")
    assert manifest["path"].is_unique
    assert manifest.groupby("group")["split"].nunique().max() == 1
    assert manifest["label"].map(PARAMS["trashnet"]["class_to_id"]).equals(manifest["class_id"])
    part = manifest.loc[manifest["split"] == split].reset_index(drop=True)
    assert len(part) > 0
    return part


def trash_image(path):
    p = PARAMS["trashnet"]
    with Image.open(ROOT / path) as img:
        img = img.convert("RGB").resize((p["width"], p["height"]), Image.Resampling.BILINEAR)
        return np.asarray(img, dtype=np.float32) / 255.0


def trash_coarse_features(paths):
    # Moyenne de chaque bloc de 8 x 8 pixels : 96 x 128 -> 12 x 16 x 3.
    features = []
    for path in paths:
        img = trash_image(path)
        reduced = img.reshape(12, 8, 16, 8, 3).mean(axis=(1, 3))
        features.append(reduced.ravel())
    return np.asarray(features, dtype=np.float32)


def beijing_data(split):
    assert split in SETS
    prep = joblib.load(PREPROCESSORS / "beijing.joblib")
    df, _ = bj.load_station(prep["station"])
    manifest = time_manifest("beijing_split.csv", df.index)
    features = prep["features"]
    assert features == PARAMS["beijing"]["features"]
    L = prep["history"]
    raw = df[features]
    causal = raw.ffill(limit=prep["ffill_limit"]).fillna(prep["median"])
    scaled = prep["scaler"].transform(causal).astype(np.float32)
    windows = sliding_window_view(scaled, L, axis=0)[:-1].transpose(0, 2, 1)
    mask = ((manifest["split"] == split) & manifest["usable"]).to_numpy()
    idx = np.flatnonzero(mask)
    assert (idx >= L).all()
    X = np.ascontiguousarray(windows[idx - L], dtype=np.float32)
    y = df[prep["target"]].to_numpy(dtype=np.float32)
    previous = y[idx - 1]
    target = y[idx]
    dates = df.index[idx]
    assert (dates - df.index[idx - 1] == pd.Timedelta(hours=1)).all()
    assert np.isfinite(X).all() and np.isfinite(target).all() and np.isfinite(previous).all()
    return X, target, dates, previous
