import csv
import glob
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

import mine as mine_mod


# ============================================================
# Experiment configuration
# ============================================================

INPUT_FOLDER = "./radar_png"
OUTPUT_FOLDER = "./experiment_outputs"
MAX_FRAMES = 10
PNG_PATTERN = "*.png"
TRANSPOSE_IMAGE = False

RANGE_BIN_LENGTH = 0.155
AZIMUTH_OFFSET_DEG = 0.0
VIS_MAX_RANGE_M = None
SHOW_BACKGROUND = True
CART_RESOLUTION = 2.0
POINT_SIZE = 5
COLOR_MODE = "raw"

MIN_RANGE_M = 15.0
NEAR_RING_M = 40.0
MID_RANGE_M = 160.0
FAR_RANGE_M = 350.0
MAX_RANGE_M = None

ENABLE_SPOKE_SUPPRESSION = True
SPOKE_ENERGY_Z_THR = 2.5
SPOKE_OCC_THR = 0.15
SPOKE_RUN_THR_RATIO = 0.15
SPOKE_ATTENUATION = 0.15
COARSE_HIGH_Q = 0.97

PERCENTILE_Q = 0.996

APPLY_MIN_SEPARATION = True
MIN_PEAK_SEPARATION = 6

APPLY_SECTOR_QUOTA = True
NUM_SECTORS = 20
MAX_POINTS_PER_SECTOR = 18

HIST_BINS = 200
GMM_RANDOM_STATE = 0
GMM_MAX_ITER = 300
GMM_REG_COVAR = 1e-6
GMM_SAMPLE_LIMIT = 50000


# ============================================================
# IO
# ============================================================

def load_png_frames(folder, pattern="*.png", max_frames=None, transpose=False):
    files = sorted(glob.glob(os.path.join(folder, pattern)))
    if max_frames is not None:
        files = files[:max_frames]

    frames = []
    for fpath in files:
        img = Image.open(fpath).convert("L")
        arr = np.asarray(img, dtype=np.float32)
        if arr.max() > 0:
            arr = arr / 255.0
        if transpose:
            arr = arr.T
        frames.append(arr)

    return files, frames


def ensure_dirs(base_dir):
    paths = {
        "base": base_dir,
        "overlays": os.path.join(base_dir, "overlays"),
        "histograms": os.path.join(base_dir, "histograms"),
        "comparisons": os.path.join(base_dir, "comparisons"),
    }
    for path in paths.values():
        os.makedirs(path, exist_ok=True)
    return paths


# ============================================================
# Shared helpers
# ============================================================

def get_range_context(image_shape):
    _, num_ranges = image_shape
    r_idx = np.arange(num_ranges, dtype=np.float32)
    r_m = r_idx * RANGE_BIN_LENGTH
    valid_range, band_near, band_mid, band_far, band_very_far = mine_mod.range_masks_from_meters(
        r_m=r_m,
        min_range_m=MIN_RANGE_M,
        near_ring_m=NEAR_RING_M,
        mid_range_m=MID_RANGE_M,
        far_range_m=FAR_RANGE_M,
        max_range_m=MAX_RANGE_M,
    )
    return {
        "r_idx": r_idx,
        "r_m": r_m,
        "valid_range": valid_range,
        "band_near": band_near,
        "band_mid": band_mid,
        "band_far": band_far,
        "band_very_far": band_very_far,
    }


def apply_spoke_suppression(image, valid_range):
    if not ENABLE_SPOKE_SUPPRESSION:
        return image.copy(), np.zeros(image.shape[0], dtype=bool), {}

    coarse_thr = np.quantile(image[:, valid_range], COARSE_HIGH_Q)
    spoke_energy = image[:, valid_range].sum(axis=1)
    spoke_occ = (image[:, valid_range] > coarse_thr).mean(axis=1)

    spoke_run = np.zeros(image.shape[0], dtype=np.float32)
    for az_idx in range(image.shape[0]):
        spoke_run[az_idx] = mine_mod.longest_true_run(image[az_idx, valid_range] > coarse_thr)

    spoke_energy_z = mine_mod.robust_zscore(spoke_energy)
    spoke_run_ratio = spoke_run / max(1, int(valid_range.sum()))

    bad_spokes = (
        (spoke_energy_z > SPOKE_ENERGY_Z_THR) |
        (spoke_occ > SPOKE_OCC_THR) |
        (spoke_run_ratio > SPOKE_RUN_THR_RATIO)
    )

    cleaned = image.copy()
    cleaned[bad_spokes, :] *= SPOKE_ATTENUATION

    dbg = {
        "coarse_thr": float(coarse_thr),
        "spoke_energy": spoke_energy,
        "spoke_energy_z": spoke_energy_z,
        "spoke_occ": spoke_occ,
        "spoke_run": spoke_run,
    }
    return cleaned, bad_spokes, dbg


def apply_min_separation(det_map, score_map, min_peak_separation):
    if not APPLY_MIN_SEPARATION or min_peak_separation <= 1:
        return det_map.copy()

    num_az, num_rg = det_map.shape
    filtered = np.zeros_like(det_map, dtype=np.uint8)

    for az_idx in range(num_az):
        bins = np.where(det_map[az_idx] > 0)[0]
        if bins.size == 0:
            continue

        keep = []
        last_kept = -10**9
        for rg_idx in bins:
            if rg_idx - last_kept >= min_peak_separation:
                keep.append(rg_idx)
                last_kept = rg_idx
                continue

            prev_rg = keep[-1]
            if score_map[az_idx, rg_idx] > score_map[az_idx, prev_rg]:
                keep[-1] = rg_idx
                last_kept = rg_idx

        filtered[az_idx, np.asarray(keep, dtype=int)] = 1

    return filtered


def apply_sector_quota(det_map, score_map, valid_range):
    if not APPLY_SECTOR_QUOTA or MAX_POINTS_PER_SECTOR is None:
        return det_map.copy()

    updated = det_map.copy()
    num_az, _ = det_map.shape
    sector_size = int(np.ceil(num_az / NUM_SECTORS))

    for sector_idx in range(NUM_SECTORS):
        az0 = sector_idx * sector_size
        az1 = min(num_az, (sector_idx + 1) * sector_size)
        if az0 >= num_az:
            continue

        block = updated[az0:az1].copy()
        block[:, ~valid_range] = 0
        az_local, rg_idx = np.where(block > 0)
        if az_local.size <= MAX_POINTS_PER_SECTOR:
            continue

        az_global = az_local + az0
        scores = score_map[az_global, rg_idx]
        order = np.argsort(scores)[::-1]
        keep = order[:MAX_POINTS_PER_SECTOR]

        keep_block = np.zeros_like(block, dtype=np.uint8)
        keep_block[az_local[keep], rg_idx[keep]] = 1

        updated[az0:az1, valid_range] = 0
        updated[az0:az1] |= keep_block

    return updated


def compute_metrics(det_map):
    _, num_rg = det_map.shape
    r_m = np.arange(num_rg, dtype=np.float32) * RANGE_BIN_LENGTH
    det_by_range = det_map.sum(axis=0)

    def count_mask(mask):
        return int(det_by_range[mask].sum())

    return {
        "total_detections": int(det_map.sum()),
        "detections_0_40m": count_mask(r_m < 40.0),
        "detections_40_160m": count_mask((r_m >= 40.0) & (r_m < 160.0)),
        "detections_160_350m": count_mask((r_m >= 160.0) & (r_m < 350.0)),
        "detections_gt_350m": count_mask(r_m >= 350.0),
    }


def format_optional(value):
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.6f}"
    return str(value)


def format_array(values):
    if values is None:
        return ""
    arr = np.asarray(values, dtype=float).ravel()
    return ";".join(f"{v:.6f}" for v in arr)


# ============================================================
# GMM thresholding
# ============================================================

def maybe_subsample(values, limit):
    if values.size <= limit:
        return values
    rng = np.random.default_rng(GMM_RANDOM_STATE)
    idx = rng.choice(values.size, size=limit, replace=False)
    return values[idx]


def gaussian_pdf(x, mean, var):
    var = max(float(var), 1e-9)
    coef = 1.0 / np.sqrt(2.0 * np.pi * var)
    expo = np.exp(-0.5 * ((x - mean) ** 2) / var)
    return coef * expo


def normal_logpdf(x, mean, var):
    var = max(float(var), 1e-9)
    return -0.5 * (np.log(2.0 * np.pi * var) + ((x - mean) ** 2) / var)


def fit_gmm_1d_em(values, n_components, max_iter=200, tol=1e-5):
    x = np.asarray(values, dtype=np.float64).ravel()
    if x.size < n_components:
        raise RuntimeError("Not enough samples for requested GMM components.")

    quantiles = np.linspace(0.1, 0.9, n_components)
    means = np.quantile(x, quantiles).astype(np.float64)
    variances = np.full(n_components, max(np.var(x), 1e-4), dtype=np.float64)
    weights = np.full(n_components, 1.0 / n_components, dtype=np.float64)

    prev_ll = None
    for _ in range(max_iter):
        log_resp = np.empty((x.size, n_components), dtype=np.float64)
        for k in range(n_components):
            log_resp[:, k] = np.log(max(weights[k], 1e-12)) + normal_logpdf(x, means[k], variances[k])

        max_log = np.max(log_resp, axis=1, keepdims=True)
        stabilized = log_resp - max_log
        resp = np.exp(stabilized)
        resp_sum = np.sum(resp, axis=1, keepdims=True)
        resp = resp / np.clip(resp_sum, 1e-12, None)

        nk = np.sum(resp, axis=0)
        weights = nk / x.size
        means = np.sum(resp * x[:, None], axis=0) / np.clip(nk, 1e-12, None)

        for k in range(n_components):
            diff = x - means[k]
            variances[k] = np.sum(resp[:, k] * diff * diff) / max(nk[k], 1e-12)
            variances[k] = max(variances[k], 1e-6)

        ll = np.sum(max_log[:, 0] + np.log(np.clip(resp_sum[:, 0], 1e-12, None)))
        if prev_ll is not None and abs(ll - prev_ll) < tol:
            break
        prev_ll = ll

    return {
        "means": means,
        "weights": weights,
        "variances": variances,
        "score": float(prev_ll / x.size) if prev_ll is not None else float("-inf"),
    }


def find_pdf_intersection(weights, means, variances, x_lo, x_hi, num_points=4096):
    if not np.isfinite(x_lo) or not np.isfinite(x_hi) or x_hi <= x_lo:
        return None

    means = np.asarray(means, dtype=float)
    order = np.argsort(means)
    bg_idx = int(order[0])
    bright_idx = int(order[-1])

    xs = np.linspace(x_lo, x_hi, num_points)
    bg_pdf = weights[bg_idx] * gaussian_pdf(xs, means[bg_idx], variances[bg_idx])
    bright_pdf = weights[bright_idx] * gaussian_pdf(xs, means[bright_idx], variances[bright_idx])
    diff = bright_pdf - bg_pdf

    sign_change = np.where(np.signbit(diff[:-1]) != np.signbit(diff[1:]))[0]
    if sign_change.size == 0:
        return None

    mid_idx = sign_change[np.argmin(np.abs(xs[sign_change] - 0.5 * (means[bg_idx] + means[bright_idx])))]
    x0 = xs[mid_idx]
    x1 = xs[mid_idx + 1]
    y0 = diff[mid_idx]
    y1 = diff[mid_idx + 1]

    denom = y1 - y0
    if abs(denom) < 1e-12:
        return float(0.5 * (x0 + x1))
    frac = -y0 / denom
    return float(x0 + frac * (x1 - x0))


def estimate_gmm_threshold(valid_values):
    fit_x = maybe_subsample(valid_values, GMM_SAMPLE_LIMIT)
    best = None

    for n_components in (2, 3):
        try:
            gmm = fit_gmm_1d_em(
                fit_x,
                n_components=n_components,
                max_iter=GMM_MAX_ITER,
                tol=1e-5,
            )
        except Exception:
            continue

        means = gmm["means"]
        weights = gmm["weights"]
        variances = gmm["variances"]

        threshold = find_pdf_intersection(
            weights=weights,
            means=means,
            variances=variances,
            x_lo=float(valid_values.min()),
            x_hi=float(valid_values.max()),
        )

        fallback_used = False
        if threshold is None or not np.isfinite(threshold):
            ordered_means = np.sort(means)
            if ordered_means.size >= 2:
                threshold = float(0.5 * (ordered_means[0] + ordered_means[-1]))
                fallback_used = True

        if threshold is None or not np.isfinite(threshold):
            continue

        if not (float(valid_values.min()) <= threshold <= float(valid_values.max())):
            ordered_means = np.sort(means)
            threshold = float(0.5 * (ordered_means[0] + ordered_means[-1]))
            fallback_used = True

        model_info = {
            "num_components": n_components,
            "threshold": float(threshold),
            "means": means,
            "weights": weights,
            "variances": variances,
            "fallback_used": fallback_used,
            "score": float(gmm["score"]),
        }

        if best is None or model_info["score"] > best["score"]:
            best = model_info

    if best is None:
        raise RuntimeError("Failed to fit 2-component and 3-component GMM models.")

    return best


# ============================================================
# Variants
# ============================================================

def run_baseline_v8(image):
    t0 = time.time()
    det_map, dbg = mine_mod.fast_maritime_filter_v8(
        image=image,
        range_bin_length=RANGE_BIN_LENGTH,
        min_range_m=MIN_RANGE_M,
        near_ring_m=NEAR_RING_M,
        mid_range_m=MID_RANGE_M,
        far_range_m=FAR_RANGE_M,
        max_range_m=MAX_RANGE_M,
        local_bg_win=81,
        range_bg_win=41,
        azimuth_bg_win=9,
        spoke_energy_z_thr=SPOKE_ENERGY_Z_THR,
        spoke_occ_thr=SPOKE_OCC_THR,
        spoke_run_thr_ratio=SPOKE_RUN_THR_RATIO,
        spoke_attenuation=SPOKE_ATTENUATION,
        coarse_high_q=COARSE_HIGH_Q,
        residual_q_near=0.998,
        residual_q_mid=0.996,
        residual_q_far=0.9965,
        residual_q_very_far=0.997,
        raw_q_near=0.995,
        raw_q_mid=0.985,
        raw_q_far=0.980,
        raw_q_very_far=0.980,
        min_peak_separation=MIN_PEAK_SEPARATION,
        support_az_win=2,
        support_rg_drift=6,
        num_sectors=NUM_SECTORS,
        max_points_per_sector_near=8,
        max_points_per_sector_mid=14,
        max_points_per_sector_far=18,
        max_points_per_sector_very_far=18,
        w_residual=1.0,
        w_raw=1.0,
        w_support=0.35,
        debug=False,
    )
    runtime = time.time() - t0

    range_ctx = get_range_context(image.shape)
    valid_values = image[:, range_ctx["valid_range"]].reshape(-1)
    threshold_value = (
        f"near_raw={0.995:.4f}|mid_raw={0.985:.4f}|far_raw={0.980:.4f}|"
        f"vfar_raw={0.980:.4f}|near_res={0.998:.4f}|mid_res={0.996:.4f}|"
        f"far_res={0.9965:.4f}|vfar_res={0.997:.4f}"
    )

    return {
        "variant_name": "Baseline_V8",
        "det_map": det_map,
        "cleaned_image": dbg["cleaned"],
        "hist_values": valid_values,
        "hist_thresholds": [],
        "runtime_sec": runtime,
        "threshold_value": threshold_value,
        "gmm_num_components": None,
        "gmm_means": None,
        "gmm_weights": None,
        "dbg": dbg,
    }


def run_global_percentile_raw(image):
    t0 = time.time()
    range_ctx = get_range_context(image.shape)
    cleaned, bad_spokes, spoke_dbg = apply_spoke_suppression(image, range_ctx["valid_range"])
    valid_values = cleaned[:, range_ctx["valid_range"]].reshape(-1)
    threshold = float(np.quantile(valid_values, PERCENTILE_Q))

    det_map = np.zeros_like(image, dtype=np.uint8)
    det_map[:, range_ctx["valid_range"]] = (cleaned[:, range_ctx["valid_range"]] > threshold).astype(np.uint8)
    det_map = apply_min_separation(det_map, cleaned, MIN_PEAK_SEPARATION)
    det_map = apply_sector_quota(det_map, cleaned, range_ctx["valid_range"])

    runtime = time.time() - t0
    dbg = {
        "cleaned": cleaned,
        "bad_spokes": bad_spokes,
        "support_map": np.zeros_like(image, dtype=np.float32),
        "spoke_dbg": spoke_dbg,
    }

    return {
        "variant_name": "GlobalPercentileRaw",
        "det_map": det_map,
        "cleaned_image": cleaned,
        "hist_values": valid_values,
        "hist_thresholds": [{"value": threshold, "label": f"percentile {PERCENTILE_Q:.4f}", "color": "tab:red"}],
        "runtime_sec": runtime,
        "threshold_value": threshold,
        "gmm_num_components": None,
        "gmm_means": None,
        "gmm_weights": None,
        "dbg": dbg,
    }


def run_global_gmm_raw(image):
    t0 = time.time()
    range_ctx = get_range_context(image.shape)
    cleaned, bad_spokes, spoke_dbg = apply_spoke_suppression(image, range_ctx["valid_range"])
    valid_values = cleaned[:, range_ctx["valid_range"]].reshape(-1)
    gmm_info = estimate_gmm_threshold(valid_values)
    threshold = gmm_info["threshold"]

    det_map = np.zeros_like(image, dtype=np.uint8)
    det_map[:, range_ctx["valid_range"]] = (cleaned[:, range_ctx["valid_range"]] > threshold).astype(np.uint8)
    det_map = apply_min_separation(det_map, cleaned, MIN_PEAK_SEPARATION)
    det_map = apply_sector_quota(det_map, cleaned, range_ctx["valid_range"])

    runtime = time.time() - t0
    dbg = {
        "cleaned": cleaned,
        "bad_spokes": bad_spokes,
        "support_map": np.zeros_like(image, dtype=np.float32),
        "spoke_dbg": spoke_dbg,
        "gmm_info": gmm_info,
    }

    hist_thresholds = [{"value": threshold, "label": f"GMM {gmm_info['num_components']}c", "color": "tab:green"}]
    for mean_idx, mean_val in enumerate(np.sort(gmm_info["means"])):
        hist_thresholds.append({"value": float(mean_val), "label": f"mean {mean_idx+1}", "color": "tab:orange"})

    return {
        "variant_name": "GlobalGMMRaw",
        "det_map": det_map,
        "cleaned_image": cleaned,
        "hist_values": valid_values,
        "hist_thresholds": hist_thresholds,
        "runtime_sec": runtime,
        "threshold_value": threshold,
        "gmm_num_components": gmm_info["num_components"],
        "gmm_means": gmm_info["means"],
        "gmm_weights": gmm_info["weights"],
        "dbg": dbg,
    }


# ============================================================
# Plotting
# ============================================================

def plot_overlay(image, det_map, dbg, title, output_path):
    fig, ax = plt.subplots(1, 1, figsize=(9, 9))

    if SHOW_BACKGROUND:
        cart_img, extent = mine_mod.polar_image_to_cartesian_background(
            image=image,
            range_bin_length=RANGE_BIN_LENGTH,
            cart_resolution=CART_RESOLUTION,
            max_range_m=VIS_MAX_RANGE_M,
            azimuth_offset_deg=AZIMUTH_OFFSET_DEG,
        )
        ax.imshow(cart_img, extent=extent, origin="lower", cmap="gray", aspect="equal")

    az_idx, rg_idx = np.where(det_map > 0)
    if az_idx.size > 0:
        theta = az_idx / det_map.shape[0] * 2.0 * np.pi + np.deg2rad(AZIMUTH_OFFSET_DEG)
        rho = rg_idx.astype(np.float32) * RANGE_BIN_LENGTH
        x = rho * np.cos(theta)
        y = rho * np.sin(theta)

        if COLOR_MODE == "residual" and "residual2" in dbg:
            colors = dbg["residual2"][az_idx, rg_idx]
            cmap = "turbo"
            label = "residual"
        elif COLOR_MODE == "support" and "support_map" in dbg:
            colors = dbg["support_map"][az_idx, rg_idx]
            cmap = "viridis"
            label = "soft support"
        elif COLOR_MODE == "range":
            colors = rho
            cmap = "viridis"
            label = "range [m]"
        else:
            colors = image[az_idx, rg_idx]
            cmap = "autumn"
            label = "raw intensity"

        sc = ax.scatter(x, y, c=colors, s=POINT_SIZE, cmap=cmap)
        cbar = plt.colorbar(sc, ax=ax)
        cbar.set_label(label)

    ax.set_title(title)
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_aspect("equal")
    ax.grid(True, linestyle="--", alpha=0.3)
    plt.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def plot_histogram(values, threshold_specs, title, output_path):
    fig, ax = plt.subplots(1, 1, figsize=(9, 5))
    ax.hist(values, bins=HIST_BINS, color="0.55", alpha=0.8, edgecolor="none")

    seen_labels = set()
    for spec in threshold_specs:
        label = spec["label"]
        draw_label = label if label not in seen_labels else None
        seen_labels.add(label)
        ax.axvline(spec["value"], color=spec["color"], linestyle="--", linewidth=2.0, label=draw_label)

    ax.set_title(title)
    ax.set_xlabel("Valid pixel intensity")
    ax.set_ylabel("Count")
    ax.grid(True, linestyle="--", alpha=0.3)
    if threshold_specs:
        ax.legend()
    plt.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def plot_comparison(image, results, frame_name, output_path):
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    for ax, result in zip(axes, results):
        cart_img, extent = mine_mod.polar_image_to_cartesian_background(
            image=image,
            range_bin_length=RANGE_BIN_LENGTH,
            cart_resolution=CART_RESOLUTION,
            max_range_m=VIS_MAX_RANGE_M,
            azimuth_offset_deg=AZIMUTH_OFFSET_DEG,
        )
        ax.imshow(cart_img, extent=extent, origin="lower", cmap="gray", aspect="equal")

        az_idx, rg_idx = np.where(result["det_map"] > 0)
        if az_idx.size > 0:
            theta = az_idx / result["det_map"].shape[0] * 2.0 * np.pi + np.deg2rad(AZIMUTH_OFFSET_DEG)
            rho = rg_idx.astype(np.float32) * RANGE_BIN_LENGTH
            x = rho * np.cos(theta)
            y = rho * np.sin(theta)
            colors = image[az_idx, rg_idx]
            ax.scatter(x, y, c=colors, s=POINT_SIZE, cmap="autumn")

        ax.set_title(result["variant_name"])
        ax.set_xlabel("x [m]")
        ax.set_ylabel("y [m]")
        ax.set_aspect("equal")
        ax.grid(True, linestyle="--", alpha=0.3)

    fig.suptitle(f"Threshold Comparison: {frame_name}")
    plt.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


# ============================================================
# Main
# ============================================================

def run_variant(variant_name, image):
    if variant_name == "Baseline_V8":
        return run_baseline_v8(image)
    if variant_name == "GlobalPercentileRaw":
        return run_global_percentile_raw(image)
    if variant_name == "GlobalGMMRaw":
        return run_global_gmm_raw(image)
    raise ValueError(f"Unknown variant: {variant_name}")


def write_csv(csv_path, rows):
    fieldnames = [
        "frame_name",
        "variant_name",
        "runtime_sec",
        "total_detections",
        "detections_0_40m",
        "detections_40_160m",
        "detections_160_350m",
        "detections_gt_350m",
        "threshold_value",
        "gmm_num_components",
        "gmm_means",
        "gmm_weights",
    ]

    with open(csv_path, "w", newline="", encoding="utf-8") as fobj:
        writer = csv.DictWriter(fobj, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def print_terminal_summary(rows):
    variants = sorted({row["variant_name"] for row in rows})
    stats = []
    for variant in variants:
        variant_rows = [row for row in rows if row["variant_name"] == variant]
        avg_det = np.mean([int(row["total_detections"]) for row in variant_rows])
        avg_runtime = np.mean([float(row["runtime_sec"]) for row in variant_rows])
        stats.append((variant, avg_det, avg_runtime))

    det_rank = sorted(stats, key=lambda item: item[1], reverse=True)
    runtime_rank = sorted(stats, key=lambda item: item[2])

    print("\n=== Average Detection Count Ranking ===")
    for rank, (variant, avg_det, avg_runtime) in enumerate(det_rank, start=1):
        print(f"{rank}. {variant}: avg_detections={avg_det:.2f}, avg_runtime={avg_runtime:.4f}s")

    print("\n=== Average Runtime Ranking ===")
    for rank, (variant, avg_det, avg_runtime) in enumerate(runtime_rank, start=1):
        print(f"{rank}. {variant}: avg_runtime={avg_runtime:.4f}s, avg_detections={avg_det:.2f}")


def main():
    output_dirs = ensure_dirs(OUTPUT_FOLDER)
    files, frames = load_png_frames(
        INPUT_FOLDER,
        pattern=PNG_PATTERN,
        max_frames=MAX_FRAMES,
        transpose=TRANSPOSE_IMAGE,
    )

    if not frames:
        raise RuntimeError(f"No PNG files found in {INPUT_FOLDER}")

    variants = ["Baseline_V8", "GlobalPercentileRaw", "GlobalGMMRaw"]
    csv_rows = []

    for frame_idx, (fpath, image) in enumerate(zip(files, frames), start=1):
        frame_name = os.path.basename(fpath)
        frame_stem = os.path.splitext(frame_name)[0]
        print(f"[{frame_idx}/{len(frames)}] Processing {frame_name}")

        frame_results = []
        for variant_name in variants:
            result = run_variant(variant_name, image)
            metrics = compute_metrics(result["det_map"])

            overlay_path = os.path.join(output_dirs["overlays"], f"{frame_stem}_{variant_name}_overlay.png")
            hist_path = os.path.join(output_dirs["histograms"], f"{frame_stem}_{variant_name}_hist.png")

            plot_overlay(
                image=image,
                det_map=result["det_map"],
                dbg=result["dbg"],
                title=f"{variant_name}\n{frame_name}",
                output_path=overlay_path,
            )
            plot_histogram(
                values=result["hist_values"],
                threshold_specs=result["hist_thresholds"],
                title=f"{variant_name} Valid-Pixel Histogram\n{frame_name}",
                output_path=hist_path,
            )

            csv_rows.append({
                "frame_name": frame_name,
                "variant_name": variant_name,
                "runtime_sec": f"{result['runtime_sec']:.6f}",
                "total_detections": metrics["total_detections"],
                "detections_0_40m": metrics["detections_0_40m"],
                "detections_40_160m": metrics["detections_40_160m"],
                "detections_160_350m": metrics["detections_160_350m"],
                "detections_gt_350m": metrics["detections_gt_350m"],
                "threshold_value": format_optional(result["threshold_value"]),
                "gmm_num_components": format_optional(result["gmm_num_components"]),
                "gmm_means": format_array(result["gmm_means"]),
                "gmm_weights": format_array(result["gmm_weights"]),
            })
            frame_results.append(result)

        comparison_path = os.path.join(output_dirs["comparisons"], f"{frame_stem}_comparison.png")
        plot_comparison(image=image, results=frame_results, frame_name=frame_name, output_path=comparison_path)

    csv_path = os.path.join(OUTPUT_FOLDER, "summary.csv")
    write_csv(csv_path, csv_rows)
    print_terminal_summary(csv_rows)
    print(f"\nSaved outputs to {OUTPUT_FOLDER}")


if __name__ == "__main__":
    main()
