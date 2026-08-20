#!/usr/bin/env python3
"""
run_urban_noise.py — End-to-end UrbanNoisePrediction pipeline.

Downloads project data, runs feature extraction (if raw data is available),
runs experiments (geo baselines, LUR, neighbourhood-enhanced models, full
comparison table), and analysis (SHAP, subgroup).

Designed for a PBS cluster.  All heavy paths are configurable; the script
creates symlinks so the original repo scripts can also find data at the
hardcoded lab-server path.

Usage (typically called from run_urban_noise.pbs):
    python run_urban_noise.py \
        --num-samples 100
"""

import os
import sys
import json
import time
import shutil
import argparse
import warnings
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.model_selection import train_test_split
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_absolute_error
from sklearn.linear_model import Ridge

warnings.filterwarnings("ignore")


# ── CLI ──────────────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser(description="UrbanNoisePrediction pipeline runner")
    p.add_argument("--base-dir", required=True,
                   help="Working directory for this project")
    p.add_argument("--data-dir", default=None,
                   help="Path to i2s_noise data folder (default: <base-dir>/i2s_noise)")
    p.add_argument("--num-samples", type=int, default=100,
                   help="Limit dataset to N samples for testing (0 = use all)")
    p.add_argument("--n-seeds", type=int, default=5,
                   help="Number of random seeds for experiments")
    p.add_argument("--skip-download", action="store_true",
                   help="Skip data download (assume data already present)")
    p.add_argument("--skip-feature-extraction", action="store_true",
                   help="Skip DINOv3/Qwen/text feature extraction (use pre-computed)")
    p.add_argument("--device", default="auto",
                   help="Device for XGBoost: 'cuda', 'cpu', or 'auto'")
    return p.parse_args()


# ── CONSTANTS ────────────────────────────────────────────────
HW_LEVEL_MAP = {
    "motorway": 4, "motorway_link": 4, "trunk": 3, "trunk_link": 3,
    "primary": 3, "primary_link": 3, "secondary": 2, "secondary_link": 2,
    "tertiary": 1, "tertiary_link": 1, "residential": 1,
    "living_street": 0, "service": 0, "unclassified": 1,
}
HW_GROUPS = {
    "major":    ["motorway", "motorway_link", "trunk", "trunk_link",
                 "primary", "primary_link"],
    "arterial": ["secondary", "secondary_link", "tertiary", "tertiary_link"],
    "local":    ["residential", "living_street", "service", "unclassified"],
}
RADII = [200, 500]
PCA_D = 64
HARDCODED_ROOT = "/media/volume/GISense/bowen/bw_disk/xiaoshu/i2s_noise"


def get_highway_col(df):
    """Find the highway/road-type column in a DataFrame, or return None."""
    for candidate in ["highway", "Highway", "road_type", "hw_type"]:
        if candidate in df.columns:
            return candidate
    return None


def get_road_dummies(labels_df):
    """Create one-hot road features from highway column, or a dummy fallback."""
    hw_col = get_highway_col(labels_df)
    if hw_col:
        return pd.get_dummies(labels_df[hw_col], prefix="hw").values.astype(np.float32)
    return np.ones((len(labels_df), 1), dtype=np.float32)


# ── HELPERS ──────────────────────────────────────────────────
def run_cmd(cmd, cwd=None):
    print(f">>> {cmd}")
    return subprocess.run(cmd, shell=True, cwd=cwd).returncode


def detect_device(preference):
    """Determine whether to use CUDA or CPU for XGBoost."""
    if preference == "auto":
        try:
            import torch
            return "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            return "cpu"
    return preference


def safe_metric(y_true, preds):
    preds = np.asarray(preds, dtype=np.float64).reshape(-1)
    valid = np.isfinite(preds)
    if not valid.any():
        preds = np.full_like(y_true, float(np.mean(y_true)), dtype=np.float64)
    elif not valid.all():
        preds = preds.copy()
        preds[~valid] = float(np.mean(preds[valid]))
    return float(r2_score(y_true, preds)), float(mean_absolute_error(y_true, preds))


# ── DATA DOWNLOAD ────────────────────────────────────────────
def download_data(base_dir, data_dir):
    """Download project data from Google Drive."""
    print("\n[DOWNLOAD] Downloading UrbanNoisePrediction data from Google Drive ...")
    os.makedirs(data_dir, exist_ok=True)

    # The data folder ID from the README
    folder_id = "158gy5aJFcgmjR60_zkKzPud73AwBDXXO"
    run_cmd(
        f'gdown --folder "{folder_id}" -O "{data_dir}"',
        cwd=base_dir,
    )
    print(f"[OK] Data downloaded to {data_dir}")


def setup_symlink(data_dir):
    """Create symlink from the hardcoded lab path to our data directory.
    Gracefully skips if permission is denied (common on HPC clusters).
    """
    try:
        parent = os.path.dirname(HARDCODED_ROOT)
        os.makedirs(parent, exist_ok=True)
        if os.path.islink(HARDCODED_ROOT):
            current = os.readlink(HARDCODED_ROOT)
            if current == data_dir:
                print(f"[OK] Symlink already correct: {HARDCODED_ROOT} -> {data_dir}")
                return
            os.unlink(HARDCODED_ROOT)
        elif os.path.isdir(HARDCODED_ROOT):
            print(f"[WARN] {HARDCODED_ROOT} already exists as a real directory; skipping symlink.")
            return
        os.symlink(data_dir, HARDCODED_ROOT)
        print(f"[OK] Created symlink: {HARDCODED_ROOT} -> {data_dir}")
    except (PermissionError, OSError) as e:
        print(f"[WARN] Could not create symlink ({e}). "
              f"This is expected on HPC clusters. "
              f"The pipeline uses --data-dir instead, so this is safe to skip.")


# ── FILE FINDER ──────────────────────────────────────────────
def find_file(root, filename, subdirs=None):
    """Search for a file in multiple locations under root.

    Checks (in order):
      1. Each path in subdirs (e.g. "dataset/clean_dataset")
      2. Flat in the root directory
    Returns the first path that exists, or None.
    """
    root = Path(root)
    if subdirs:
        for sd in subdirs:
            p = root / sd / filename
            if p.exists():
                return p
    # Flat fallback
    p = root / filename
    if p.exists():
        return p
    return None


# ── DATA LOADING ─────────────────────────────────────────────
def load_labels(data_dir):
    """Load edge labels and centroids.

    Handles both nested (dataset/clean_dataset/) and flat directory layouts,
    and tries alternative label file names (edge_labels_clean.csv, austin_noise.csv).
    """
    root = Path(data_dir)
    search_dirs = ["dataset/clean_dataset", "dataset", ""]

    # Try to find labels file — it may be named differently
    # Prefer clean_dataset_with_batch.csv (has edge_id, noise_clean, highway)
    # over austin_noise.csv (only has lat, lon, noise)
    labels_path = find_file(root, "edge_labels_clean.csv", search_dirs)
    if labels_path is None:
        labels_path = find_file(root, "clean_dataset_with_batch.csv", search_dirs)
    if labels_path is None:
        labels_path = find_file(root, "austin_noise.csv", search_dirs)
    if labels_path is None:
        # List what IS in the directory so the user can diagnose
        files = sorted(os.listdir(data_dir)) if os.path.isdir(data_dir) else []
        raise FileNotFoundError(
            f"Labels file not found in {data_dir}.\n"
            f"Looked for: edge_labels_clean.csv, austin_noise.csv, clean_dataset_with_batch.csv\n"
            f"Files present: {files}"
        )

    print(f"  Using labels file: {labels_path}")
    labels = pd.read_csv(labels_path)

    # Handle different column names for noise values
    if "noise_clean" in labels.columns:
        noise_col = "noise_clean"
    elif "noise" in labels.columns:
        noise_col = "noise"
    elif "Noise" in labels.columns:
        noise_col = "Noise"
    else:
        # Try to find any column with 'noise' in name
        noise_cols = [c for c in labels.columns if "noise" in c.lower()]
        if noise_cols:
            noise_col = noise_cols[0]
        else:
            raise ValueError(f"No noise column found in {labels_path}. Columns: {list(labels.columns)}")

    print(f"  Using noise column: '{noise_col}'")

    # Clean: drop rows with missing noise or edge_id
    labels = labels.dropna(subset=[noise_col])
    if "edge_id" not in labels.columns:
        # Check alternative names
        eid_cols = [c for c in labels.columns if "edge" in c.lower() and "id" in c.lower()]
        if eid_cols:
            labels = labels.rename(columns={eid_cols[0]: "edge_id"})
        else:
            # Use index as edge_id
            labels["edge_id"] = labels.index.astype(str)

    label_ids = labels["edge_id"].astype(str).values
    y = labels[noise_col].values.astype(np.float32)

    # Find centroids
    centroids_path = find_file(root, "edge_centroids.csv", search_dirs)
    centroids = pd.read_csv(centroids_path) if centroids_path else None
    if centroids is not None:
        centroids["edge_id"] = centroids["edge_id"].astype(str)
        cent_map = dict(zip(centroids["edge_id"], zip(centroids["lat"], centroids["lon"])))
        print(f"  Centroids loaded: {len(cent_map)} entries")
    else:
        cent_map = {}
        print("  [WARN] edge_centroids.csv not found — using default coordinates")

    lats = np.array([cent_map.get(e, (30.3, -97.7))[0] for e in label_ids])
    lons = np.array([cent_map.get(e, (30.3, -97.7))[1] for e in label_ids])
    coords_m = np.column_stack([
        lats * 111000,
        lons * 111000 * np.cos(np.radians(30.3)),
    ])

    hw_col = None
    for candidate in ["highway", "Highway", "road_type", "hw_type"]:
        if candidate in labels.columns:
            hw_col = candidate
            break
    if hw_col:
        hw_type = labels[hw_col].fillna("unclassified").str.lower().str.strip().values
    else:
        hw_type = np.array(["unclassified"] * len(labels))
        print("  [WARN] No highway/road_type column found — using 'unclassified' for all")

    hw_level = np.array([HW_LEVEL_MAP.get(h, 1) for h in hw_type], dtype=np.float32)

    return labels, label_ids, y, coords_m, lats, lons, hw_type, hw_level


def load_features(data_dir, label_ids, n):
    """Load pre-computed feature arrays. Returns dict of available features.

    Handles both nested and flat directory layouts.
    """
    root = Path(data_dir)
    features = {}

    # Visual (DINOv3) features — check nested then flat
    eids_path = find_file(root, "edge_ids_v3_stage2_compatible.npy",
                          ["outputs/dinov3_stage2_compatible", "outputs", ""])
    feats_path = find_file(root, "dino_feats_v3_stage2_compatible.npy",
                           ["outputs/dinov3_stage2_compatible", "outputs", ""])
    if eids_path and feats_path:
        eids = np.array([str(x) for x in np.load(eids_path, allow_pickle=True)])
        dall = np.load(feats_path)
        if dall.ndim == 3:
            dall = dall.mean(axis=1).astype(np.float32)
        else:
            dall = dall.astype(np.float32)
        dmap = {e: i for i, e in enumerate(eids)}
        didx = np.array([dmap.get(e, -1) for e in label_ids])
        vis = np.zeros((n, dall.shape[1]), dtype=np.float32)
        vis[didx != -1] = dall[didx[didx != -1]]
        features["vis"] = vis
        print(f"  Visual features loaded: {vis.shape}")
    else:
        print("  [WARN] DINOv3 features not found — visual modality skipped.")

    # Audio features — check nested then flat
    audio_path = find_file(root, "audio_mel_stats_road.npy", ["ae", ""])
    if audio_path:
        audio = np.load(audio_path).astype(np.float32)
        if len(audio) >= n:
            features["audio"] = audio[:n]
            print(f"  Audio features loaded: {audio[:n].shape}")
        else:
            print(f"  [WARN] Audio features shape mismatch ({len(audio)} vs {n})")
    else:
        print("  [WARN] Audio features not found — audio modality skipped.")

    # Text features — check nested then flat
    text_path = find_file(root, "text_features.npy", ["ae", ""])
    if text_path:
        text = np.load(text_path).astype(np.float32)
        if len(text) >= n:
            features["text"] = text[:n]
            print(f"  Text features loaded: {text[:n].shape}")
        else:
            print(f"  [WARN] Text features shape mismatch ({len(text)} vs {n})")
    else:
        print("  [WARN] Text features not found — text modality skipped.")

    # AlphaEarth features — check nested then flat
    ae_csv_path = find_file(root, "alphaearth_austin_2022.csv", ["ae", ""])
    if ae_csv_path:
        ae_df = pd.read_csv(ae_csv_path).drop(columns=["system:index", ".geo"], errors="ignore")
        ae_df["edge_id"] = ae_df["edge_id"].astype(str)
        ae_cols = sorted([c for c in ae_df.columns if c.startswith("A")],
                         key=lambda x: int(x[1:]))
        ae_m = pd.DataFrame({"edge_id": label_ids}).merge(
            ae_df[["edge_id"] + ae_cols], on="edge_id", how="left"
        )
        for col in ae_cols:
            ae_m[col] = ae_m[col].fillna(ae_m[col].mean())
        features["ae"] = ae_m[ae_cols].values.astype(np.float32)
        print(f"  AlphaEarth features loaded: {features['ae'].shape}")
    else:
        print("  [WARN] AlphaEarth CSV not found — AE modality skipped.")

    return features


# ── NEIGHBOURHOOD FEATURE BUILDERS ──────────────────────────
def build_nbr(feats_pc, coords_m, radii=RADII):
    """Build IDW-weighted neighbourhood features."""
    n, d = len(coords_m), feats_pc.shape[1]
    tree = cKDTree(coords_m)
    out = np.zeros((n, len(radii) * (d + 1)), dtype=np.float32)
    for ri, r in enumerate(radii):
        col = ri * (d + 1)
        for i in range(n):
            nb = [j for j in tree.query_ball_point(coords_m[i], r) if j != i]
            if not nb:
                _, idx = tree.query(coords_m[i], k=min(10, n))
                nb = [j for j in idx if j != i]
            if not nb:
                continue
            nb = np.array(nb, dtype=int)
            w = 1.0 / (np.linalg.norm(coords_m[nb] - coords_m[i], axis=1) ** 2 + 25.0)
            w /= w.sum()
            out[i, col:col + d] = np.average(feats_pc[nb], axis=0, weights=w)
            out[i, col + d] = len(nb)
    return out


def build_road_nbr(road_oh, hw_lv, coords_m, radii=RADII):
    """Build neighbourhood features for road-type one-hot vectors."""
    n, rd = len(coords_m), road_oh.shape[1]
    tree = cKDTree(coords_m)
    out = np.zeros((n, len(radii) * (rd + 1)), dtype=np.float32)
    for ri, r in enumerate(radii):
        col = ri * (rd + 1)
        for i in range(n):
            nb = [j for j in tree.query_ball_point(coords_m[i], r) if j != i]
            if not nb:
                _, idx = tree.query(coords_m[i], k=min(10, n))
                nb = [j for j in idx if j != i]
            if not nb:
                continue
            nb = np.array(nb, dtype=int)
            w = 1.0 / (np.linalg.norm(coords_m[nb] - coords_m[i], axis=1) ** 2 + 25.0)
            w /= w.sum()
            out[i, col:col + rd] = np.average(road_oh[nb], axis=0, weights=w)
            out[i, col + rd] = hw_lv[nb].max()
    return out


# ── XGBoost FACTORY ──────────────────────────────────────────
def make_xgb(device, seed=0, **overrides):
    """Return an XGBRegressor with default parameters."""
    try:
        from xgboost import XGBRegressor
    except ImportError:
        raise ImportError("xgboost is required. Install with: pip install xgboost")
    params = dict(
        n_estimators=2000, learning_rate=0.01, max_depth=7,
        subsample=0.75, colsample_bytree=0.7,
        tree_method="hist", device=device,
        n_jobs=-1, verbosity=0, random_state=seed,
    )
    params.update(overrides)
    return XGBRegressor(**params)


# ── EXPERIMENT: GEO BASELINES ───────────────────────────────
def run_geo_baselines(y, coords_m, n_seeds, out_dir):
    """Nearest-neighbour, IDW, simple Kriging, GWR baselines."""
    print("\n" + "=" * 60)
    print("  GEO BASELINES")
    print("=" * 60)
    n = len(y)

    def predict_nn(ctr, ytr, cte, k=1):
        tree = cKDTree(ctr)
        k = min(k, len(ytr))
        d, idx = tree.query(cte, k=k)
        return ytr[idx] if k == 1 else ytr[idx].mean(axis=1)

    def predict_idw(ctr, ytr, cte, power=2, k=20):
        tree = cKDTree(ctr)
        k = min(k, len(ytr))
        dists, idx = tree.query(cte, k=k)
        if k == 1:
            return ytr[idx]
        dists = np.maximum(dists, 1e-3)
        w = 1.0 / (dists ** power)
        w = w / np.maximum(w.sum(axis=1, keepdims=True), 1e-12)
        return (w * ytr[idx]).sum(axis=1)

    methods = {
        "NN (k=1)":            lambda c, y, t: predict_nn(c, y, t, k=1),
        "NN (k=5)":            lambda c, y, t: predict_nn(c, y, t, k=5),
        "IDW (p=1, k=20)":     lambda c, y, t: predict_idw(c, y, t, power=1, k=20),
        "IDW (p=2, k=20)":     lambda c, y, t: predict_idw(c, y, t, power=2, k=20),
    }

    rows = []
    for name, fn in methods.items():
        r2s, maes = [], []
        for seed in range(n_seeds):
            tr, te = train_test_split(np.arange(n), test_size=0.2, random_state=seed)
            try:
                preds = fn(coords_m[tr], y[tr], coords_m[te])
                r2, mae = safe_metric(y[te], preds)
            except Exception as ex:
                print(f"  {name} seed={seed} failed: {ex}")
                r2, mae = float("nan"), float("nan")
            r2s.append(r2)
            maes.append(mae)
            rows.append({"method": name, "seed": seed, "r2": r2, "mae": mae})
        r2_mean = np.nanmean(r2s)
        r2_std = np.nanstd(r2s)
        print(f"  {name:25s}: R²={r2_mean:.4f} ± {r2_std:.4f}  "
              f"MAE={np.nanmean(maes):.3f}")

    df = pd.DataFrame(rows)
    agg = df.groupby("method", as_index=False).agg(
        r2_mean=("r2", "mean"), r2_std=("r2", "std"),
        mae_mean=("mae", "mean"),
    )
    df.to_csv(os.path.join(out_dir, "geo_baselines_random.csv"), index=False)
    agg.to_csv(os.path.join(out_dir, "geo_baselines_random_agg.csv"), index=False)
    print(f"  Saved to {out_dir}/geo_baselines_*.csv")
    return df


# ── EXPERIMENT: LUR BASELINE ────────────────────────────────
def run_lur_baseline(y, coords_m, hw_level, hw_type, n_seeds, device, out_dir):
    """Land-use regression baselines."""
    print("\n" + "=" * 60)
    print("  LUR BASELINES")
    print("=" * 60)
    n = len(y)

    group_masks = {}
    for grp, cls in HW_GROUPS.items():
        group_masks[grp] = np.array([h in cls for h in hw_type], dtype=bool)

    # Build LUR features
    print("  Building LUR features ...")
    tree_all = cKDTree(coords_m)
    group_trees = {grp: (cKDTree(coords_m[mask]) if mask.any() else None)
                   for grp, mask in group_masks.items()}
    lur_radii = [100, 200, 500]
    feat_rows = []

    for i in range(n):
        pt, row = coords_m[i], []
        # Distance to nearest per group
        for grp in ["major", "arterial", "local"]:
            t = group_trees[grp]
            if t is None:
                row.append(9999.0)
                continue
            d, _ = t.query(pt, k=min(5, t.data.shape[0]))
            found = False
            for dist in (d if isinstance(d, np.ndarray) else [d]):
                if dist > 0.5:
                    row.append(float(dist))
                    found = True
                    break
            if not found:
                row.append(9999.0)

        # Per-radius features
        for r in lur_radii:
            nb = np.array(tree_all.query_ball_point(pt, r), dtype=int)
            nb = nb[nb != i]
            if len(nb) == 0:
                row.extend([0.0] * 6)
            else:
                nb_lv = hw_level[nb]
                for grp in ["major", "arterial", "local"]:
                    row.append(float(group_masks[grp][nb].sum()))
                row.append(float(nb_lv.max()))
                row.append(float(len(nb)) / (np.pi * (r / 1000) ** 2))
                dst = np.linalg.norm(coords_m[nb] - pt, axis=1) + 1.0
                row.append(float(np.sum(nb_lv / dst)))

        # Group fractions within 500m
        nb500 = np.array(tree_all.query_ball_point(pt, 500), dtype=int)
        nb500 = nb500[nb500 != i]
        total = max(len(nb500), 1)
        for grp in ["major", "arterial", "local"]:
            row.append(float(group_masks[grp][nb500].sum()) / total)

        feat_rows.append(row)

    lur = np.array(feat_rows, dtype=np.float32)
    print(f"  LUR features shape: {lur.shape}")

    from xgboost import XGBRegressor
    configs = {
        "LUR (Ridge)":   ("ridge", lur),
        "LUR (XGBoost)": ("xgb",   lur),
    }

    rows = []
    for name, (mtype, X) in configs.items():
        r2s, maes = [], []
        for seed in range(n_seeds):
            tr, te = train_test_split(np.arange(n), test_size=0.2, random_state=seed)
            if mtype == "ridge":
                sc = StandardScaler()
                m = Ridge(alpha=10.0)
                m.fit(sc.fit_transform(X[tr]), y[tr])
                p = m.predict(sc.transform(X[te]))
            else:
                m = make_xgb(device, seed=seed)
                m.fit(X[tr], y[tr])
                p = m.predict(X[te])
            r2s.append(float(r2_score(y[te], p)))
            maes.append(float(mean_absolute_error(y[te], p)))
            rows.append({"config": name, "model": mtype, "seed": seed,
                          "r2": r2s[-1], "mae": maes[-1]})
        print(f"  {name:22s}: R²={np.mean(r2s):.4f} ± {np.std(r2s):.4f}  "
              f"MAE={np.mean(maes):.3f}")

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out_dir, "lur_results.csv"), index=False)
    agg = df.groupby(["config", "model"]).agg(
        r2_mean=("r2", "mean"), r2_std=("r2", "std"), mae_mean=("mae", "mean")
    ).reset_index()
    agg.to_csv(os.path.join(out_dir, "lur_results_agg.csv"), index=False)
    print(f"  Saved to {out_dir}/lur_results*.csv")
    return df


# ── EXPERIMENT: NEIGHBOURHOOD PREDICTION ────────────────────
def run_neighbourhood_experiment(y, coords_m, labels_df, features, hw_level,
                                  device, out_dir):
    """Compare single-location vs neighbourhood-enhanced features."""
    print("\n" + "=" * 60)
    print("  NEIGHBOURHOOD EXPERIMENT (single vs nbr)")
    print("=" * 60)
    n = len(y)
    tr, te = train_test_split(np.arange(n), test_size=0.2, random_state=0)

    # Road features
    road = get_road_dummies(labels_df)
    hw_lv = hw_level / 4.0

    def fit_pca(X, d, name):
        sc = StandardScaler().fit(X[tr])
        pca = PCA(min(d, X.shape[1]), random_state=42).fit(sc.transform(X[tr]))
        print(f"    PCA {name}: {X.shape[1]}d -> {min(d, X.shape[1])}d")
        return pca.transform(sc.transform(X))

    configs = {}

    # Road features (always available)
    configs["Road         single"] = road
    road_nbr = build_road_nbr(road, hw_lv, coords_m)
    configs["Road         nbr"] = np.hstack([road, road_nbr])

    # Optional modalities
    all_single = [road]
    all_nbr = [road, road_nbr]

    for mod_name, key in [("Visual", "vis"), ("Audio", "audio"),
                          ("Text", "text"), ("AlphaEarth", "ae")]:
        if key not in features:
            continue
        feat = features[key]
        pc = fit_pca(feat, 16, mod_name.lower())
        nbr = build_nbr(pc, coords_m)

        configs[f"{mod_name:<12} single"] = feat
        configs[f"{mod_name:<12} nbr"] = np.hstack([feat, nbr])
        all_single.append(feat)
        all_nbr.extend([feat, nbr])

    configs["ALL          single"] = np.hstack(all_single)
    configs["ALL          nbr"] = np.hstack(all_nbr)

    results = {}
    for name, X in configs.items():
        m = make_xgb(device, seed=0)
        m.fit(X[tr], y[tr])
        p = m.predict(X[te])
        r2 = float(r2_score(y[te], p))
        mae = float(mean_absolute_error(y[te], p))
        results[name] = (r2, mae)
        print(f"  {name:<42}  R²={r2:.4f}  MAE={mae:.3f}  dim={X.shape[1]}")

    # Save predictions from ALL-nbr for downstream analysis
    if "ALL          nbr" in configs:
        X_alln = configs["ALL          nbr"]
        m = make_xgb(device, seed=0)
        m.fit(X_alln[tr], y[tr])
        pred_all = m.predict(X_alln)
        pd.DataFrame({"pred": pred_all}).to_csv(
            os.path.join(out_dir, "predictions.csv"), index=False
        )

    # Summary
    print("\n  SUMMARY: single vs neighbourhood gain")
    for mod in ["Visual", "Audio", "Road", "Text", "AlphaEarth", "ALL"]:
        s_key = f"{mod:<12} single"
        n_key = f"{mod:<12} nbr"
        if s_key in results and n_key in results:
            r_s, r_n = results[s_key][0], results[n_key][0]
            print(f"    {mod:<12}  single={r_s:.4f}  nbr={r_n:.4f}  "
                  f"delta={r_n - r_s:+.4f}")

    return results


# ── EXPERIMENT: MULTI-MODEL TABLE ────────────────────────────
def run_table_experiment(y, coords_m, labels_df, features, hw_level,
                          n_seeds, device, out_dir):
    """Run the full comparison table across configs × regressors × seeds."""
    print("\n" + "=" * 60)
    print("  MULTI-MODEL COMPARISON TABLE")
    print("=" * 60)
    n = len(y)
    tr0, _ = train_test_split(np.arange(n), test_size=0.2, random_state=0)

    road = get_road_dummies(labels_df)
    hw_lv = hw_level / 4.0

    def fit_pca(X, d):
        sc = StandardScaler().fit(X[tr0])
        return PCA(min(d, X.shape[1]), random_state=42).fit(
            sc.transform(X[tr0])).transform(sc.transform(X))

    # Build feature matrices
    all_s = [road]
    all_n = [road]

    Rn = np.hstack([road, build_road_nbr(road, hw_lv, coords_m)])
    all_n_parts = [road, build_road_nbr(road, hw_lv, coords_m)]

    feature_blocks = {}
    for key, name_s, name_n in [("vis", "V-s", "V-n"), ("audio", "A-s", "A-n"),
                                 ("text", "T-s", "T-n"), ("ae", "E-s", "E-n")]:
        if key not in features:
            continue
        feat = features[key]
        pc = fit_pca(feat, PCA_D)
        nbr = build_nbr(pc, coords_m)
        feature_blocks[name_s] = feat
        feature_blocks[name_n] = np.hstack([feat, nbr])
        all_s.append(feat)
        all_n_parts.extend([feat, nbr])

    feature_blocks["R-s"] = road
    feature_blocks["R-n"] = Rn

    configs = dict(feature_blocks)
    configs["ALL-S"] = np.hstack(all_s)
    configs["ALL-N"] = np.hstack(all_n_parts)

    # Regressors
    from sklearn.ensemble import RandomForestRegressor
    from xgboost import XGBRegressor
    try:
        from lightgbm import LGBMRegressor
        has_lgb = True
    except ImportError:
        has_lgb = False

    regressors = {
        "Ridge": lambda s: Ridge(alpha=10.0),
        "RF":    lambda s: RandomForestRegressor(n_estimators=300, n_jobs=-1, random_state=42),
        "XGB":   lambda s: make_xgb(device, seed=s),
    }
    if has_lgb:
        regressors["LGB"] = lambda s: LGBMRegressor(
            n_estimators=1500, learning_rate=0.02, num_leaves=63,
            subsample=0.75, colsample_bytree=0.7, n_jobs=-1,
            verbose=-1, random_state=42,
        )

    seeds = list(range(n_seeds))
    total = len(configs) * len(regressors) * len(seeds)
    print(f"  {len(configs)} configs x {len(regressors)} regressors x "
          f"{len(seeds)} seeds = {total} fits")

    results, done, t0 = [], 0, time.time()

    for cfg_name, X in configs.items():
        X_lin = StandardScaler().fit(X[tr0]).transform(X)
        for seed in seeds:
            tr, te = train_test_split(np.arange(n), test_size=0.2, random_state=seed)
            for reg_name, reg_fn in regressors.items():
                m = reg_fn(seed)
                if reg_name in ("Ridge",):
                    Xtr, Xte = X_lin[tr], X_lin[te]
                else:
                    Xtr, Xte = X[tr], X[te]
                m.fit(Xtr, y[tr])
                p = m.predict(Xte)
                results.append({
                    "config": cfg_name, "regressor": reg_name, "seed": seed,
                    "r2": float(r2_score(y[te], p)),
                    "mae": float(mean_absolute_error(y[te], p)),
                    "dim": X.shape[1],
                })
                done += 1

        elapsed = time.time() - t0
        eta = elapsed / done * (total - done) if done else 0
        print(f"    [{done:>4}/{total}] {cfg_name:<22}  "
              f"elapsed={elapsed:.0f}s  ETA={eta:.0f}s")

    df = pd.DataFrame(results)
    df.to_csv(os.path.join(out_dir, "final_table_results.csv"), index=False)

    # Pretty-print
    pivot = df.groupby(["config", "regressor"])["r2"].mean().reset_index()
    table = pivot.pivot_table(index="config", columns="regressor",
                               values="r2", aggfunc="mean")
    reg_order = [r for r in ["Ridge", "RF", "LGB", "XGB"] if r in table.columns]

    print(f"\n  {'Config':<22}" + "".join(f"  {r:>7}" for r in reg_order))
    print("  " + "-" * (22 + 9 * len(reg_order)))
    for cfg in configs:
        row = f"  {cfg:<22}"
        for reg in reg_order:
            try:
                row += f"  {table.loc[cfg, reg]:>7.4f}"
            except Exception:
                row += f"  {'N/A':>7}"
        print(row)
    print(f"\n  Saved -> {out_dir}/final_table_results.csv")
    return df


# ── ANALYSIS: SHAP ──────────────────────────────────────────
def run_shap_analysis(y, coords_m, labels_df, features, hw_level,
                       device, out_dir):
    """SHAP feature-importance analysis on the ALL-N model."""
    print("\n" + "=" * 60)
    print("  SHAP ANALYSIS")
    print("=" * 60)

    import xgboost as xgb

    n = len(y)
    tr, te = train_test_split(np.arange(n), test_size=0.2, random_state=0)

    road = get_road_dummies(labels_df)
    hw_lv = hw_level / 4.0

    def fit_pca(X, d):
        sc = StandardScaler().fit(X[tr])
        return PCA(min(d, X.shape[1]), random_state=42).fit(
            sc.transform(X[tr])).transform(sc.transform(X))

    blocks = {"road_s": road}
    road_nbr = build_road_nbr(road, hw_lv, coords_m)
    blocks["road_nbr"] = road_nbr

    for key, prefix in [("vis", "vis"), ("audio", "aud"),
                         ("text", "text"), ("ae", "ae")]:
        if key not in features:
            continue
        feat = features[key]
        pc = fit_pca(feat, PCA_D)
        nbr = build_nbr(pc, coords_m)
        blocks[f"{prefix}_s"] = feat
        blocks[f"{prefix}_nbr"] = nbr

    X = np.hstack(list(blocks.values()))
    print(f"  ALL-N dim: {X.shape[1]}")

    layout = {}
    col = 0
    for name, arr in blocks.items():
        layout[name] = [col, col + arr.shape[1]]
        col += arr.shape[1]

    with open(os.path.join(out_dir, "feature_layout.json"), "w") as f:
        json.dump(layout, f, indent=2)

    m = make_xgb(device, seed=0)
    m.fit(X[tr], y[tr])

    shap_vals = m.get_booster().predict(
        xgb.DMatrix(X[te]), pred_contribs=True
    )[:, :-1].astype(np.float32)
    np.save(os.path.join(out_dir, "shap_values.npy"), shap_vals)
    print(f"  SHAP matrix: {shap_vals.shape}")

    total_abs = np.abs(shap_vals).sum()
    rows = []
    for name, (c0, c1) in layout.items():
        sv = shap_vals[:, c0:c1]
        rows.append({
            "block": name,
            "n_features": c1 - c0,
            "mean_abs_shap": float(np.abs(sv).mean()),
            "pct_total": float(np.abs(sv).sum() / total_abs * 100),
            "mean_shap": float(sv.mean()),
        })
    summary = pd.DataFrame(rows)
    summary.to_csv(os.path.join(out_dir, "shap_block_summary.csv"), index=False)
    print("  SHAP block summary:")
    for _, r in summary.iterrows():
        print(f"    {r['block']:20s}  |SHAP|={r['mean_abs_shap']:.4f}  "
              f"pct={r['pct_total']:.1f}%")

    print(f"  Saved to {out_dir}/shap_*.csv")


# ── ANALYSIS: SUBGROUP ──────────────────────────────────────
def run_subgroup_analysis(y, coords_m, labels_df, features, hw_level,
                           lats, lons, n_seeds, device, out_dir):
    """Evaluate ALL-N model across geographic / road-type subgroups."""
    print("\n" + "=" * 60)
    print("  SUBGROUP ANALYSIS")
    print("=" * 60)
    n = len(y)

    road = get_road_dummies(labels_df)
    hw_lv = hw_level / 4.0
    tr0, _ = train_test_split(np.arange(n), test_size=0.2, random_state=0)

    def fit_pca(X, d):
        sc = StandardScaler().fit(X[tr0])
        return PCA(min(d, X.shape[1]), random_state=42).fit(
            sc.transform(X[tr0])).transform(sc.transform(X))

    parts = [road, build_road_nbr(road, hw_lv, coords_m)]
    for key in ["vis", "audio", "text", "ae"]:
        if key not in features:
            continue
        feat = features[key]
        pc = fit_pca(feat, PCA_D)
        nbr = build_nbr(pc, coords_m)
        parts.extend([feat, nbr])

    X_alln = np.hstack(parts)

    lat_med = np.median(lats)
    hw_col = get_highway_col(labels_df)
    if hw_col:
        hw_mask = labels_df[hw_col].isin(
            ["motorway", "motorway_link", "trunk", "trunk_link"]
        ).values
    else:
        hw_mask = np.zeros(n, dtype=bool)
    hw_coords = coords_m[hw_mask]
    if len(hw_coords) > 0:
        hw_dists, _ = cKDTree(hw_coords).query(coords_m, k=1)
    else:
        hw_dists = np.full(n, 9999.0)

    subgroups = {
        "Overall":      np.ones(n, dtype=bool),
        "North":        lats > lat_med,
        "South":        lats <= lat_med,
        "Near highway": hw_dists <= 500,
        "Far highway":  hw_dists > 500,
    }

    seed_preds = []
    for seed in range(n_seeds):
        tr, te = train_test_split(np.arange(n), test_size=0.2, random_state=seed)
        m = make_xgb(device, seed=seed)
        m.fit(X_alln[tr], y[tr])
        pred = m.predict(X_alln[te])
        seed_preds.append((te, pred))
        print(f"    seed={seed}: R²={r2_score(y[te], pred):.4f}")

    results = []
    for name, full_mask in subgroups.items():
        r2s = []
        for seed, (te, pred) in enumerate(seed_preds):
            te_mask = full_mask[te]
            if te_mask.sum() < 5:
                continue
            r2s.append(r2_score(y[te][te_mask], pred[te_mask]))
        n_te = full_mask[seed_preds[0][0]].sum() if seed_preds else 0
        results.append({
            "Subgroup": name,
            "N_test": int(n_te),
            "R2_mean": np.mean(r2s) if r2s else float("nan"),
            "R2_std": np.std(r2s) if r2s else float("nan"),
        })

    df = pd.DataFrame(results)
    df.to_csv(os.path.join(out_dir, "subgroup_results.csv"), index=False)
    print("\n  SUBGROUP RESULTS (ALL-N)")
    for _, row in df.iterrows():
        print(f"    {row['Subgroup']:15s}  n={row['N_test']:4d}  "
              f"R²={row['R2_mean']:.3f} ± {row['R2_std']:.3f}")
    print(f"  Saved to {out_dir}/subgroup_results.csv")


# ── FEATURE EXTRACTION (optional) ───────────────────────────
def run_feature_extraction(data_dir, repo_dir, device):
    """Run DINOv3 and text-encoding feature extraction.
    Only runs if the pre-computed features do NOT exist."""
    root = Path(data_dir)
    dinov3_dir = root / "outputs" / "dinov3_stage2_compatible"
    feats_path = dinov3_dir / "dino_feats_v3_stage2_compatible.npy"
    text_path = root / "ae" / "text_features.npy"

    if feats_path.exists() and text_path.exists():
        print("  [OK] Pre-computed features already exist. Skipping extraction.")
        return

    script_dir = Path(repo_dir) / "1_feature_extraction"
    if not script_dir.exists():
        print("  [WARN] Feature extraction scripts not found. Skipping.")
        return

    # DINOv3
    if not feats_path.exists():
        print("  Running DINOv3 feature extraction ...")
        dinov3_script = script_dir / "dinov3.py"
        if dinov3_script.exists():
            run_cmd(
                f'python "{dinov3_script}" '
                f'--root "{data_dir}" --device {device} --batch_size 32',
                cwd=repo_dir,
            )

    # Captions (Qwen) — only if captions file doesn't exist
    captions_path = root / "text" / "captions2.jsonl"
    if not captions_path.exists():
        print("  Running Qwen caption generation ...")
        caption_script = script_dir / "caption_qwen_transformers.py"
        if caption_script.exists():
            run_cmd(f'python "{caption_script}"', cwd=repo_dir)

    # Text encoding
    if not text_path.exists():
        print("  Running text encoding ...")
        text_script = script_dir / "task1_encode_text.py"
        if text_script.exists():
            run_cmd(f'python "{text_script}"', cwd=repo_dir)


# ── MAIN ─────────────────────────────────────────────────────
def main():
    args = parse_args()
    base_dir = os.path.abspath(args.base_dir)
    data_dir = args.data_dir or os.path.join(base_dir, "i2s_noise")
    repo_dir = os.path.join(base_dir, "UrbanNoisePrediction")
    out_dir = os.path.join(data_dir, "ae")
    device = detect_device(args.device)
    os.makedirs(out_dir, exist_ok=True)

    print("=" * 70)
    print("  UrbanNoisePrediction Pipeline")
    print(f"  Base dir      : {base_dir}")
    print(f"  Data dir      : {data_dir}")
    print(f"  Repo dir      : {repo_dir}")
    print(f"  Output dir    : {out_dir}")
    print(f"  Num samples   : {args.num_samples if args.num_samples > 0 else 'ALL'}")
    print(f"  N seeds       : {args.n_seeds}")
    print(f"  Device        : {device}")
    print("=" * 70)

    # ── Step 1: Download data ──
    if not args.skip_download:
        download_data(base_dir, data_dir)

    # ── Step 2: Create symlink for path compatibility ──
    setup_symlink(data_dir)

    # ── Step 3: Feature extraction (optional) ──
    if not args.skip_feature_extraction:
        run_feature_extraction(data_dir, repo_dir, device)

    # ── Step 4: Load data ──
    print("\n[LOAD] Loading labels and coordinates ...")
    labels_df, label_ids, y, coords_m, lats, lons, hw_type, hw_level = \
        load_labels(data_dir)
    n_full = len(y)
    print(f"  Full dataset: {n_full} samples")

    # Subsample if requested
    if args.num_samples > 0 and args.num_samples < n_full:
        np.random.seed(42)
        idx = np.sort(np.random.choice(n_full, args.num_samples, replace=False))
        labels_df = labels_df.iloc[idx].reset_index(drop=True)
        label_ids = label_ids[idx]
        y = y[idx]
        coords_m = coords_m[idx]
        lats = lats[idx]
        lons = lons[idx]
        hw_type = hw_type[idx]
        hw_level = hw_level[idx]
        n = len(y)
        print(f"  Subsampled to {n} samples for testing.")
    else:
        n = n_full
        idx = None

    # ── Step 5: Load features ──
    print("\n[LOAD] Loading pre-computed features ...")
    features = load_features(data_dir, label_ids, n)

    # Subsample features if we subsampled labels
    if idx is not None:
        for key in list(features.keys()):
            feat = features[key]
            if len(feat) == n_full:
                features[key] = feat[idx]
            elif len(feat) != n:
                print(f"  [WARN] Feature '{key}' has {len(feat)} rows, "
                      f"expected {n_full} or {n}. Dropping.")
                del features[key]

    available = ", ".join(features.keys()) or "(none)"
    print(f"  Available modalities: {available}")

    # ── Step 6: Geo baselines ──
    run_geo_baselines(y, coords_m, args.n_seeds, out_dir)

    # ── Step 7: LUR baselines ──
    run_lur_baseline(y, coords_m, hw_level, hw_type, args.n_seeds, device, out_dir)

    # ── Step 8: Neighbourhood experiment ──
    run_neighbourhood_experiment(
        y, coords_m, labels_df, features, hw_level, device, out_dir
    )

    # ── Step 9: Multi-model table ──
    run_table_experiment(
        y, coords_m, labels_df, features, hw_level,
        args.n_seeds, device, out_dir
    )

    # ── Step 10: SHAP analysis ──
    if features:
        run_shap_analysis(
            y, coords_m, labels_df, features, hw_level, device, out_dir
        )

    # ── Step 11: Subgroup analysis ──
    if features:
        run_subgroup_analysis(
            y, coords_m, labels_df, features, hw_level,
            lats, lons, args.n_seeds, device, out_dir
        )

    # ── Summary ──
    print("\n" + "=" * 70)
    print("  PIPELINE COMPLETE")
    print("=" * 70)
    print(f"  Results saved to: {out_dir}")
    csv_files = [f for f in os.listdir(out_dir) if f.endswith(".csv")]
    npy_files = [f for f in os.listdir(out_dir) if f.endswith(".npy")]
    print(f"  CSV outputs: {len(csv_files)}")
    for f in sorted(csv_files):
        print(f"    - {f}")
    print(f"  NPY outputs: {len(npy_files)}")
    for f in sorted(npy_files):
        print(f"    - {f}")


if __name__ == "__main__":
    main()