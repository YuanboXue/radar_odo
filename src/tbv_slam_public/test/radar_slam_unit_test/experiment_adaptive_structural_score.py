import csv
import glob
import os
import time
from collections import deque
from itertools import product

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

import k_strongest as kstrong_mod
import mine as mine_mod


# ============================================================
# Experiment configuration
# ============================================================

INPUT_FOLDER = "./radar_png"
OUTPUT_FOLDER = "./experiment_outputs_adaptive_structural_score"
PNG_PATTERN = "*.png"
MAX_FRAMES = 10
TRANSPOSE_IMAGE = False

RANGE_BIN_LENGTH = 0.155
AZIMUTH_OFFSET_DEG = 0.0
VIS_MAX_RANGE_M = None
SHOW_BACKGROUND = True
CART_RESOLUTION = 2.0
POINT_SIZE = 5
HIST_BINS = 200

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

GLOBAL_PERCENTILE_BASELINE = 99.6
GLOBAL_BASELINE_MIN_SEPARATION = 6
GLOBAL_BASELINE_USE_SECTOR_QUOTA = True
GLOBAL_BASELINE_NUM_SECTORS = 20
GLOBAL_BASELINE_MAX_POINTS_PER_SECTOR = 18

K_STRONGEST_Z_MIN = 40
K_STRONGEST_K = 12
K_STRONGEST_MIN_DISTANCE_M = 3.0

# Full cross-products would be too large on long radar sequences, so the sweep
# uses representative tight/medium/loose settings from the requested ranges.
NORMALIZATION_CONFIGS = [
    {"az_norm_win": 1, "rg_norm_win": 7},
    {"az_norm_win": 1, "rg_norm_win": 11},
    {"az_norm_win": 2, "rg_norm_win": 15},
]

CANDIDATE_GATE_CONFIGS = [
    {"candidate_z_percentile": 95.0, "p_raw_soft": 97.5},
    {"candidate_z_percentile": 97.0, "p_raw_soft": 98.0},
    {"candidate_z_percentile": 98.0, "p_raw_soft": 98.5},
]

SUPPORT_CONFIGS = [
    {"az_support_win": 1, "rg_support_win": 4},
    {"az_support_win": 2, "rg_support_win": 8},
]

SCORE_WEIGHT_PRESETS = {
    "balanced": {
        "w_z": 0.28,
        "w_excess": 0.14,
        "w_support": 0.22,
        "w_size": 0.14,
        "w_span": 0.14,
        "w_elong": 0.06,
        "w_raw": 0.02,
    },
    "support_heavy": {
        "w_z": 0.20,
        "w_excess": 0.08,
        "w_support": 0.34,
        "w_size": 0.12,
        "w_span": 0.16,
        "w_elong": 0.06,
        "w_raw": 0.04,
    },
    "component_heavy": {
        "w_z": 0.18,
        "w_excess": 0.08,
        "w_support": 0.14,
        "w_size": 0.20,
        "w_span": 0.24,
        "w_elong": 0.12,
        "w_raw": 0.04,
    },
}

FINAL_SELECTION_CONFIGS = [
    {"score_percentile": 97.0, "use_sector_balance": True},
    {"score_percentile": 98.0, "use_sector_balance": True},
    {"score_percentile": 99.0, "use_sector_balance": True},
    {"score_percentile": 98.0, "use_sector_balance": False},
]

MIN_COMPONENT_SIZE_PIXELS = 6
MIN_COMPONENT_AZIMUTH_SPAN = 3
MIN_COMPONENT_RANGE_SPAN_BINS = 6

THIN_AZIMUTH_STEP = 2
THIN_RANGE_STEP = 4
USE_LIGHT_SECTOR_QUOTA = True
NUM_SECTORS = 20
MAX_POINTS_PER_SECTOR = 28
EPS = 1e-6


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


def ensure_output_dirs(base_dir, frame_stem):
    frame_dir = os.path.join(base_dir, frame_stem)
    dirs = {
        "base": base_dir,
        "frame": frame_dir,
        "histograms": os.path.join(frame_dir, "histograms"),
        "diagnostics": os.path.join(frame_dir, "diagnostics"),
    }
    for path in dirs.values():
        os.makedirs(path, exist_ok=True)
    return dirs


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


def prepare_frame_context(image):
    range_ctx = get_range_context(image.shape)
    cleaned, bad_spokes, spoke_dbg = apply_spoke_suppression(image, range_ctx["valid_range"])
    valid_values = cleaned[:, range_ctx["valid_range"]].reshape(-1)
    valid_mask_2d = np.zeros_like(image, dtype=bool)
    valid_mask_2d[:, range_ctx["valid_range"]] = True
    return {
        "range_ctx": range_ctx,
        "cleaned": cleaned,
        "valid_values": valid_values,
        "valid_mask_2d": valid_mask_2d,
        "bad_spokes": bad_spokes,
        "spoke_dbg": spoke_dbg,
    }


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


def compute_point_statistics(det_map, raw_image, z_local_map=None, score_map=None):
    az_idx, rg_idx = np.where(det_map > 0)
    if az_idx.size == 0:
        return {
            "mean_retained_raw_intensity": 0.0,
            "mean_retained_z_local": 0.0,
            "mean_retained_score": 0.0,
            "mean_retained_range_m": 0.0,
        }

    mean_z = 0.0
    if z_local_map is not None:
        mean_z = float(np.mean(z_local_map[az_idx, rg_idx]))

    mean_score = 0.0
    if score_map is not None:
        mean_score = float(np.mean(score_map[az_idx, rg_idx]))

    return {
        "mean_retained_raw_intensity": float(np.mean(raw_image[az_idx, rg_idx])),
        "mean_retained_z_local": mean_z,
        "mean_retained_score": mean_score,
        "mean_retained_range_m": float(np.mean(rg_idx.astype(np.float32) * RANGE_BIN_LENGTH)),
    }


def circular_span(indices, total_bins):
    if len(indices) == 0:
        return 0
    uniq = np.unique(np.asarray(indices, dtype=int))
    if uniq.size == 1:
        return 1
    diffs = np.diff(uniq)
    wrap_gap = uniq[0] + total_bins - uniq[-1]
    largest_gap = int(np.max(np.concatenate([diffs, np.array([wrap_gap])])))
    return int(total_bins - largest_gap + 1)


def make_neighbor_offsets(az_radius, rg_radius):
    offsets = []
    for da in range(-az_radius, az_radius + 1):
        for dr in range(-rg_radius, rg_radius + 1):
            if da == 0 and dr == 0:
                continue
            offsets.append((da, dr))
    return offsets


def rectangular_neighbor_count(mask, az_win, rg_win):
    mask_i = mask.astype(np.int32)
    if az_win > 0:
        mask_az = np.vstack([mask_i[-az_win:], mask_i, mask_i[:az_win]])
    else:
        mask_az = mask_i
    if rg_win > 0:
        mask_pad = np.pad(mask_az, ((0, 0), (rg_win, rg_win)), mode="constant")
    else:
        mask_pad = mask_az

    integral = np.pad(mask_pad, ((1, 0), (1, 0)), mode="constant").cumsum(axis=0).cumsum(axis=1)
    num_az, num_rg = mask.shape
    y1 = np.arange(num_az)[:, None]
    y2 = y1 + 2 * az_win
    x1 = np.arange(num_rg)[None, :]
    x2 = x1 + 2 * rg_win
    return integral[y2 + 1, x2 + 1] - integral[y1, x2 + 1] - integral[y2 + 1, x1] + integral[y1, x1]


def extract_connected_components(mask, az_radius, rg_radius):
    num_az, num_rg = mask.shape
    offsets = make_neighbor_offsets(az_radius, rg_radius)
    visited = np.zeros_like(mask, dtype=bool)
    components = []

    for az_start, rg_start in np.argwhere(mask):
        az_start = int(az_start)
        rg_start = int(rg_start)
        if visited[az_start, rg_start]:
            continue

        queue = deque([(az_start, rg_start)])
        visited[az_start, rg_start] = True
        component = []

        while queue:
            az_idx, rg_idx = queue.popleft()
            component.append((az_idx, rg_idx))
            for da, dr in offsets:
                az2 = (az_idx + da) % num_az
                rg2 = rg_idx + dr
                if rg2 < 0 or rg2 >= num_rg:
                    continue
                if visited[az2, rg2] or not mask[az2, rg2]:
                    continue
                visited[az2, rg2] = True
                queue.append((az2, rg2))

        components.append(component)

    return components


def component_stats(component_points, num_az):
    az_idx = np.array([p[0] for p in component_points], dtype=int)
    rg_idx = np.array([p[1] for p in component_points], dtype=int)
    pixel_count = int(len(component_points))
    azimuth_span = circular_span(az_idx, num_az)
    range_span_bins = int(rg_idx.max() - rg_idx.min() + 1) if rg_idx.size > 0 else 0
    bounding_box_area = int(max(1, azimuth_span * max(1, range_span_bins)))
    density = float(pixel_count) / float(bounding_box_area)
    elongation = float(max(azimuth_span, range_span_bins)) / float(max(1, min(azimuth_span, range_span_bins)))
    return {
        "pixel_count": pixel_count,
        "azimuth_span": azimuth_span,
        "range_span_bins": range_span_bins,
        "bounding_box_area": bounding_box_area,
        "density": density,
        "elongation": elongation,
        "span_max": float(max(azimuth_span, range_span_bins)),
    }


def build_component_feature_maps(mask, az_radius, rg_radius):
    components = extract_connected_components(mask, az_radius, rg_radius)
    num_az = mask.shape[0]

    size_map = np.zeros_like(mask, dtype=np.float32)
    az_span_map = np.zeros_like(mask, dtype=np.float32)
    rg_span_map = np.zeros_like(mask, dtype=np.float32)
    span_map = np.zeros_like(mask, dtype=np.float32)
    density_map = np.zeros_like(mask, dtype=np.float32)
    elong_map = np.zeros_like(mask, dtype=np.float32)
    stats_list = []

    for component in components:
        stats = component_stats(component, num_az)
        stats_list.append(stats)
        for az_idx, rg_idx in component:
            size_map[az_idx, rg_idx] = stats["pixel_count"]
            az_span_map[az_idx, rg_idx] = stats["azimuth_span"]
            rg_span_map[az_idx, rg_idx] = stats["range_span_bins"]
            span_map[az_idx, rg_idx] = stats["span_max"]
            density_map[az_idx, rg_idx] = stats["density"]
            elong_map[az_idx, rg_idx] = stats["elongation"]

    return {
        "components": components,
        "stats_list": stats_list,
        "size_map": size_map,
        "az_span_map": az_span_map,
        "rg_span_map": rg_span_map,
        "span_map": span_map,
        "density_map": density_map,
        "elong_map": elong_map,
    }


def filter_components_shape_aware(mask, az_radius, rg_radius, min_size, min_az_span, min_rg_span):
    components = extract_connected_components(mask, az_radius, rg_radius)
    num_az = mask.shape[0]
    kept_mask = np.zeros_like(mask, dtype=bool)
    before_stats = []
    kept_stats = []
    tiny_component_pixels = 0

    for component in components:
        stats = component_stats(component, num_az)
        before_stats.append(stats)

        is_tiny = (
            stats["pixel_count"] < min_size and
            stats["azimuth_span"] < min_az_span and
            stats["range_span_bins"] < min_rg_span
        )
        if is_tiny:
            tiny_component_pixels += stats["pixel_count"]

        keep = (
            stats["pixel_count"] >= min_size or
            stats["azimuth_span"] >= min_az_span or
            stats["range_span_bins"] >= min_rg_span
        )
        if keep:
            kept_stats.append(stats)
            for az_idx, rg_idx in component:
                kept_mask[az_idx, rg_idx] = True

    total_pixels_before = int(sum(stats["pixel_count"] for stats in before_stats))
    return kept_mask, {
        "num_components_before_filter": int(len(before_stats)),
        "num_components_after_filter": int(len(kept_stats)),
        "mean_component_size": float(np.mean([s["pixel_count"] for s in kept_stats])) if kept_stats else 0.0,
        "median_component_size": float(np.median([s["pixel_count"] for s in kept_stats])) if kept_stats else 0.0,
        "mean_azimuth_span": float(np.mean([s["azimuth_span"] for s in kept_stats])) if kept_stats else 0.0,
        "mean_range_span_bins": float(np.mean([s["range_span_bins"] for s in kept_stats])) if kept_stats else 0.0,
        "mean_component_density": float(np.mean([s["density"] for s in kept_stats])) if kept_stats else 0.0,
        "mean_component_elongation": float(np.mean([s["elongation"] for s in kept_stats])) if kept_stats else 0.0,
        "tiny_components_before_filter": int(sum(
            1 for s in before_stats
            if s["pixel_count"] < min_size and s["azimuth_span"] < min_az_span and s["range_span_bins"] < min_rg_span
        )),
        "tiny_component_fraction_before_filter": float(tiny_component_pixels) / float(max(total_pixels_before, 1)),
    }


def thin_mask_by_blocks(mask, score_map, az_step, rg_step):
    num_az, num_rg = mask.shape
    det_map = np.zeros_like(mask, dtype=np.uint8)

    for az0 in range(0, num_az, az_step):
        az1 = min(num_az, az0 + az_step)
        for rg0 in range(0, num_rg, rg_step):
            rg1 = min(num_rg, rg0 + rg_step)
            block = mask[az0:az1, rg0:rg1]
            if not np.any(block):
                continue
            score_block = score_map[az0:az1, rg0:rg1].copy()
            score_block[~block] = -np.inf
            flat_idx = int(np.argmax(score_block))
            local_az, local_rg = np.unravel_index(flat_idx, block.shape)
            det_map[az0 + local_az, rg0 + local_rg] = 1

    return det_map


def apply_min_separation(det_map, score_map, min_peak_separation):
    if min_peak_separation <= 1:
        return det_map.copy()

    filtered = np.zeros_like(det_map, dtype=np.uint8)
    for az_idx in range(det_map.shape[0]):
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


def apply_sector_quota(det_map, score_map, valid_range, num_sectors, max_points_per_sector):
    if max_points_per_sector is None:
        return det_map.copy()

    updated = det_map.copy()
    num_az, _ = det_map.shape
    sector_size = int(np.ceil(num_az / num_sectors))

    for sector_idx in range(num_sectors):
        az0 = sector_idx * sector_size
        az1 = min(num_az, (sector_idx + 1) * sector_size)
        if az0 >= num_az:
            continue
        block = updated[az0:az1].copy()
        block[:, ~valid_range] = 0
        az_local, rg_idx = np.where(block > 0)
        if az_local.size <= max_points_per_sector:
            continue
        az_global = az_local + az0
        scores = score_map[az_global, rg_idx]
        keep = np.argsort(scores)[::-1][:max_points_per_sector]
        keep_block = np.zeros_like(block, dtype=np.uint8)
        keep_block[az_local[keep], rg_idx[keep]] = 1
        updated[az0:az1, valid_range] = 0
        updated[az0:az1] |= keep_block

    return updated


def normalize_on_mask(values, mask, low_q=5.0, high_q=95.0):
    output = np.zeros_like(values, dtype=np.float32)
    masked_values = values[mask]
    if masked_values.size == 0:
        return output

    lo = float(np.percentile(masked_values, low_q))
    hi = float(np.percentile(masked_values, high_q))
    if hi <= lo + EPS:
        if np.max(masked_values) <= np.min(masked_values) + EPS:
            return output
        lo = float(np.min(masked_values))
        hi = float(np.max(masked_values))

    output[mask] = np.clip((values[mask] - lo) / float(max(hi - lo, EPS)), 0.0, 1.0)
    return output


def local_mean_std_maps(image, az_win, rg_win):
    # Median/MAD would be more robust, but on 400x6448 radar frames and a sweep
    # across many settings it becomes expensive without extra dependencies. This
    # mean/std fallback stays adaptive and deterministic while reusing the fast
    # moving-average helpers already present in mine.py.
    rg_kernel = 2 * rg_win + 1
    az_kernel = 2 * az_win + 1

    mean_rg = mine_mod.moving_average_axis1(image, rg_kernel)
    local_mean = mine_mod.moving_average_axis0_wrap(mean_rg, az_kernel)

    sq_rg = mine_mod.moving_average_axis1(image * image, rg_kernel)
    local_mean_sq = mine_mod.moving_average_axis0_wrap(sq_rg, az_kernel)
    local_var = np.maximum(local_mean_sq - local_mean * local_mean, 0.0)
    local_std = np.sqrt(local_var + EPS)

    excess_local = image - local_mean
    z_local = excess_local / (local_std + EPS)
    return {
        "local_center": local_mean.astype(np.float32),
        "local_scale": local_std.astype(np.float32),
        "excess_local": excess_local.astype(np.float32),
        "z_local": z_local.astype(np.float32),
    }


def compute_noise_proxy(result):
    total = max(int(result["total_detections"]), 1)
    near_fraction = float(result["detections_0_40m"]) / float(total)
    tiny_fraction = float(result.get("tiny_component_fraction_before_filter", 0.0))
    return near_fraction + 0.5 * tiny_fraction


def format_variant_label(result):
    if result["variant_name"] == "KStrongestRaw":
        return f"KStrongestRaw\nk={K_STRONGEST_K}"
    if result["variant_name"] != "AdaptiveStructuralScoreRaw":
        return result["variant_name"]
    params = result["params"]
    return (
        "AdaptiveStructuralScoreRaw\n"
        f"norm=({params['az_norm_win']},{params['rg_norm_win']}) "
        f"gate=({params['candidate_z_percentile']:.0f},{params['p_raw_soft']:.1f})\n"
        f"sup=({params['az_support_win']},{params['rg_support_win']}) "
        f"{params['score_preset']} sel={params['score_percentile']:.0f}%"
    )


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
        min_peak_separation=6,
        support_az_win=2,
        support_rg_drift=6,
        num_sectors=20,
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

    result = {
        "variant_name": "Baseline_V8",
        "det_map": det_map,
        "raw_for_hist": valid_values,
        "z_for_hist": np.array([], dtype=np.float32),
        "score_for_hist": np.array([], dtype=np.float32),
        "hist_thresholds_raw": [],
        "hist_thresholds_z": [],
        "hist_thresholds_score": [],
        "runtime_sec": runtime,
        "params": {},
        "dbg": dbg,
    }
    result.update(compute_metrics(det_map))
    result.update(compute_point_statistics(det_map, image, None, None))
    result["noise_proxy"] = compute_noise_proxy(result)
    return result


def run_global_percentile_raw(image, frame_ctx):
    t0 = time.time()
    range_ctx = frame_ctx["range_ctx"]
    cleaned = frame_ctx["cleaned"]
    valid_values = frame_ctx["valid_values"]
    threshold = float(np.percentile(valid_values, GLOBAL_PERCENTILE_BASELINE))

    det_map = np.zeros_like(image, dtype=np.uint8)
    det_map[:, range_ctx["valid_range"]] = (cleaned[:, range_ctx["valid_range"]] > threshold).astype(np.uint8)
    det_map = apply_min_separation(det_map, cleaned, GLOBAL_BASELINE_MIN_SEPARATION)
    if GLOBAL_BASELINE_USE_SECTOR_QUOTA:
        det_map = apply_sector_quota(
            det_map,
            cleaned,
            range_ctx["valid_range"],
            num_sectors=GLOBAL_BASELINE_NUM_SECTORS,
            max_points_per_sector=GLOBAL_BASELINE_MAX_POINTS_PER_SECTOR,
        )

    runtime = time.time() - t0
    result = {
        "variant_name": "GlobalPercentileRaw",
        "det_map": det_map,
        "raw_for_hist": valid_values,
        "z_for_hist": np.array([], dtype=np.float32),
        "score_for_hist": np.array([], dtype=np.float32),
        "hist_thresholds_raw": [{"value": threshold, "label": f"global {GLOBAL_PERCENTILE_BASELINE:.1f}%", "color": "tab:red"}],
        "hist_thresholds_z": [],
        "hist_thresholds_score": [],
        "runtime_sec": runtime,
        "params": {},
        "dbg": {
            "cleaned": cleaned,
            "bad_spokes": frame_ctx["bad_spokes"],
            "spoke_dbg": frame_ctx["spoke_dbg"],
        },
    }
    result.update(compute_metrics(det_map))
    result.update(compute_point_statistics(det_map, image, None, None))
    result["noise_proxy"] = compute_noise_proxy(result)
    return result


def run_k_strongest_raw(image):
    t0 = time.time()
    range_ctx = get_range_context(image.shape)
    valid_values = image[:, range_ctx["valid_range"]].reshape(-1)
    det_map = kstrong_mod.k_strongest_original(
        image=image,
        z_min=K_STRONGEST_Z_MIN,
        k_strongest=K_STRONGEST_K,
        range_bin_length=RANGE_BIN_LENGTH,
        min_distance=K_STRONGEST_MIN_DISTANCE_M,
        debug=False,
    ).astype(np.uint8)
    runtime = time.time() - t0

    result = {
        "variant_name": "KStrongestRaw",
        "det_map": det_map,
        "raw_for_hist": valid_values,
        "z_for_hist": np.array([], dtype=np.float32),
        "score_for_hist": np.array([], dtype=np.float32),
        "hist_thresholds_raw": [],
        "hist_thresholds_z": [],
        "hist_thresholds_score": [],
        "runtime_sec": runtime,
        "params": {},
        "dbg": {
            "z_min": K_STRONGEST_Z_MIN,
            "k_strongest": K_STRONGEST_K,
            "min_distance_m": K_STRONGEST_MIN_DISTANCE_M,
        },
    }
    result.update(compute_metrics(det_map))
    result.update(compute_point_statistics(det_map, image, None, None))
    result["noise_proxy"] = compute_noise_proxy(result)
    return result


def build_stage_context(frame_ctx, norm_maps, stage_params):
    cleaned = frame_ctx["cleaned"]
    valid_values = frame_ctx["valid_values"]
    valid_range = frame_ctx["range_ctx"]["valid_range"]
    valid_mask_2d = frame_ctx["valid_mask_2d"]
    z_local = norm_maps["z_local"]
    excess_local = norm_maps["excess_local"]

    z_valid = z_local[:, valid_range].reshape(-1)
    t_z_gate = float(np.percentile(z_valid, stage_params["candidate_z_percentile"]))
    t_raw_soft = float(np.percentile(valid_values, stage_params["p_raw_soft"]))

    candidate_mask = valid_mask_2d & ((z_local > t_z_gate) | (cleaned > t_raw_soft))
    local_support_count = rectangular_neighbor_count(
        candidate_mask,
        stage_params["az_support_win"],
        stage_params["rg_support_win"],
    ) - candidate_mask.astype(np.int32)
    component_features = build_component_feature_maps(
        candidate_mask,
        az_radius=stage_params["az_support_win"],
        rg_radius=stage_params["rg_support_win"],
    )

    z_norm = normalize_on_mask(z_local, candidate_mask)
    excess_norm = normalize_on_mask(excess_local, candidate_mask)
    support_norm = normalize_on_mask(local_support_count.astype(np.float32), candidate_mask)
    size_norm = normalize_on_mask(component_features["size_map"], candidate_mask)
    span_norm = normalize_on_mask(component_features["span_map"], candidate_mask)
    elong_norm = normalize_on_mask(component_features["elong_map"], candidate_mask)
    raw_norm = normalize_on_mask(cleaned, candidate_mask)

    return {
        "cleaned": cleaned,
        "candidate_mask": candidate_mask,
        "local_support_count": local_support_count.astype(np.float32),
        "component_features": component_features,
        "z_local": z_local,
        "excess_local": excess_local,
        "z_norm": z_norm,
        "excess_norm": excess_norm,
        "support_norm": support_norm,
        "size_norm": size_norm,
        "span_norm": span_norm,
        "elong_norm": elong_norm,
        "raw_norm": raw_norm,
        "z_for_hist": z_valid.astype(np.float32),
        "t_z_gate": t_z_gate,
        "t_raw_soft": t_raw_soft,
    }


def run_adaptive_structural_score_raw(image, frame_ctx, stage_ctx, params):
    t0 = time.time()
    weights = SCORE_WEIGHT_PRESETS[params["score_preset"]]
    weight_sum = float(sum(weights.values()))

    score_map = (
        weights["w_z"] * stage_ctx["z_norm"] +
        weights["w_excess"] * stage_ctx["excess_norm"] +
        weights["w_support"] * stage_ctx["support_norm"] +
        weights["w_size"] * stage_ctx["size_norm"] +
        weights["w_span"] * stage_ctx["span_norm"] +
        weights["w_elong"] * stage_ctx["elong_norm"] +
        weights["w_raw"] * stage_ctx["raw_norm"]
    ) / max(weight_sum, EPS)

    candidate_mask = stage_ctx["candidate_mask"]
    candidate_scores = score_map[candidate_mask]
    if candidate_scores.size == 0:
        score_threshold = float("inf")
        score_selected_mask = np.zeros_like(candidate_mask, dtype=bool)
    else:
        score_threshold = float(np.percentile(candidate_scores, params["score_percentile"]))
        score_selected_mask = candidate_mask & (score_map >= score_threshold)

    filtered_mask, component_info = filter_components_shape_aware(
        score_selected_mask,
        az_radius=params["az_support_win"],
        rg_radius=params["rg_support_win"],
        min_size=MIN_COMPONENT_SIZE_PIXELS,
        min_az_span=MIN_COMPONENT_AZIMUTH_SPAN,
        min_rg_span=MIN_COMPONENT_RANGE_SPAN_BINS,
    )

    det_map = thin_mask_by_blocks(
        filtered_mask,
        score_map=score_map,
        az_step=THIN_AZIMUTH_STEP,
        rg_step=THIN_RANGE_STEP,
    )
    if USE_LIGHT_SECTOR_QUOTA and params["use_sector_balance"]:
        det_map = apply_sector_quota(
            det_map,
            score_map,
            frame_ctx["range_ctx"]["valid_range"],
            num_sectors=NUM_SECTORS,
            max_points_per_sector=MAX_POINTS_PER_SECTOR,
        )

    runtime = time.time() - t0
    result = {
        "variant_name": "AdaptiveStructuralScoreRaw",
        "det_map": det_map,
        "raw_for_hist": frame_ctx["valid_values"],
        "z_for_hist": stage_ctx["z_for_hist"],
        "score_for_hist": candidate_scores.astype(np.float32),
        "hist_thresholds_raw": [{"value": stage_ctx["t_raw_soft"], "label": f"raw soft {params['p_raw_soft']:.1f}%", "color": "tab:blue"}],
        "hist_thresholds_z": [{"value": stage_ctx["t_z_gate"], "label": f"z gate {params['candidate_z_percentile']:.0f}%", "color": "tab:orange"}],
        "hist_thresholds_score": [{"value": score_threshold, "label": f"score {params['score_percentile']:.0f}%", "color": "tab:green"}],
        "runtime_sec": runtime,
        "params": dict(params),
        "dbg": {
            "candidate_mask": candidate_mask,
            "score_selected_mask": score_selected_mask,
            "filtered_mask": filtered_mask,
            "z_local": stage_ctx["z_local"],
            "score_map": score_map,
            "local_support_count": stage_ctx["local_support_count"],
        },
        "candidate_count": int(candidate_mask.sum()),
        "score_selected_count": int(score_selected_mask.sum()),
        "raw_gate_threshold": stage_ctx["t_raw_soft"],
        "z_gate_threshold": stage_ctx["t_z_gate"],
        "score_threshold": score_threshold,
    }
    result.update(component_info)
    result.update(compute_metrics(det_map))
    result.update(compute_point_statistics(det_map, image, stage_ctx["z_local"], score_map))
    result["noise_proxy"] = compute_noise_proxy(result)
    return result


def plot_overlay(image, det_map, title, output_path):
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
        colors = image[az_idx, rg_idx]
        sc = ax.scatter(x, y, c=colors, s=POINT_SIZE, cmap="autumn")
        cbar = plt.colorbar(sc, ax=ax)
        cbar.set_label("raw intensity")

    ax.set_title(title)
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_aspect("equal")
    ax.grid(True, linestyle="--", alpha=0.3)
    plt.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def plot_histogram(values, threshold_specs, title, xlabel, output_path):
    fig, ax = plt.subplots(1, 1, figsize=(9, 5))
    if values.size > 0:
        ax.hist(values, bins=HIST_BINS, color="0.55", alpha=0.8, edgecolor="none")
    seen = set()
    for spec in threshold_specs:
        label = spec["label"]
        draw_label = label if label not in seen else None
        seen.add(label)
        ax.axvline(spec["value"], color=spec["color"], linestyle="--", linewidth=2.0, label=draw_label)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Count")
    ax.grid(True, linestyle="--", alpha=0.3)
    if threshold_specs:
        ax.legend()
    plt.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def plot_scalar_map(image_like, title, output_path, cmap):
    fig, ax = plt.subplots(1, 1, figsize=(9, 9))
    cart_img, extent = mine_mod.polar_image_to_cartesian_background(
        image=image_like,
        range_bin_length=RANGE_BIN_LENGTH,
        cart_resolution=CART_RESOLUTION,
        max_range_m=VIS_MAX_RANGE_M,
        azimuth_offset_deg=AZIMUTH_OFFSET_DEG,
    )
    im = ax.imshow(cart_img, extent=extent, origin="lower", cmap=cmap, aspect="equal")
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label("value")
    ax.set_title(title)
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_aspect("equal")
    ax.grid(True, linestyle="--", alpha=0.3)
    plt.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def plot_comparison(image, results, frame_name, output_path):
    fig, axes = plt.subplots(1, len(results), figsize=(6 * len(results), 6))
    if len(results) == 1:
        axes = [axes]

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

        ax.set_title(format_variant_label(result))
        ax.set_xlabel("x [m]")
        ax.set_ylabel("y [m]")
        ax.set_aspect("equal")
        ax.grid(True, linestyle="--", alpha=0.3)

    fig.suptitle(f"AdaptiveStructuralScore comparison: {frame_name}")
    plt.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def adaptive_stage_grid():
    grid = []
    for norm_cfg, gate_cfg, support_cfg in product(
        NORMALIZATION_CONFIGS,
        CANDIDATE_GATE_CONFIGS,
        SUPPORT_CONFIGS,
    ):
        params = {
            **norm_cfg,
            **gate_cfg,
            **support_cfg,
        }
        grid.append(params)
    return grid


def adaptive_param_grid():
    grid = []
    for stage_cfg, score_preset, selection_cfg in product(
        adaptive_stage_grid(),
        SCORE_WEIGHT_PRESETS.keys(),
        FINAL_SELECTION_CONFIGS,
    ):
        params = {
            **stage_cfg,
            "score_preset": str(score_preset),
            **selection_cfg,
        }
        grid.append(params)
    return grid


def result_to_csv_row(frame_name, result):
    row = {
        "frame_name": frame_name,
        "variant_name": result["variant_name"],
        "runtime_sec": f"{result['runtime_sec']:.6f}",
        "total_detections": result["total_detections"],
        "detections_0_40m": result["detections_0_40m"],
        "detections_40_160m": result["detections_40_160m"],
        "detections_160_350m": result["detections_160_350m"],
        "detections_gt_350m": result["detections_gt_350m"],
        "az_norm_win": "",
        "rg_norm_win": "",
        "candidate_z_percentile": "",
        "p_raw_soft": "",
        "az_support_win": "",
        "rg_support_win": "",
        "score_weight_preset": "",
        "score_percentile": "",
        "use_sector_balance": "",
        "raw_gate_threshold": "",
        "z_gate_threshold": "",
        "score_threshold": "",
        "candidate_count": "",
        "score_selected_count": "",
        "num_components_before_filter": "",
        "num_components_after_filter": "",
        "mean_component_size": "",
        "median_component_size": "",
        "mean_azimuth_span": "",
        "mean_range_span_bins": "",
        "mean_component_elongation": "",
        "mean_retained_raw_intensity": f"{result['mean_retained_raw_intensity']:.6f}",
        "mean_retained_z_local": f"{result['mean_retained_z_local']:.6f}",
        "mean_retained_score": f"{result['mean_retained_score']:.6f}",
        "mean_retained_range_m": f"{result['mean_retained_range_m']:.6f}",
        "tiny_components_before_filter": "",
        "tiny_component_fraction_before_filter": "",
        "noise_proxy": f"{result['noise_proxy']:.6f}",
    }

    if result["variant_name"] == "AdaptiveStructuralScoreRaw":
        row.update({
            "az_norm_win": result["params"]["az_norm_win"],
            "rg_norm_win": result["params"]["rg_norm_win"],
            "candidate_z_percentile": f"{result['params']['candidate_z_percentile']:.1f}",
            "p_raw_soft": f"{result['params']['p_raw_soft']:.1f}",
            "az_support_win": result["params"]["az_support_win"],
            "rg_support_win": result["params"]["rg_support_win"],
            "score_weight_preset": result["params"]["score_preset"],
            "score_percentile": f"{result['params']['score_percentile']:.1f}",
            "use_sector_balance": int(bool(result["params"]["use_sector_balance"])),
            "raw_gate_threshold": f"{result['raw_gate_threshold']:.6f}",
            "z_gate_threshold": f"{result['z_gate_threshold']:.6f}",
            "score_threshold": f"{result['score_threshold']:.6f}",
            "candidate_count": result["candidate_count"],
            "score_selected_count": result["score_selected_count"],
            "num_components_before_filter": result["num_components_before_filter"],
            "num_components_after_filter": result["num_components_after_filter"],
            "mean_component_size": f"{result['mean_component_size']:.6f}",
            "median_component_size": f"{result['median_component_size']:.6f}",
            "mean_azimuth_span": f"{result['mean_azimuth_span']:.6f}",
            "mean_range_span_bins": f"{result['mean_range_span_bins']:.6f}",
            "mean_component_elongation": f"{result['mean_component_elongation']:.6f}",
            "tiny_components_before_filter": result["tiny_components_before_filter"],
            "tiny_component_fraction_before_filter": f"{result['tiny_component_fraction_before_filter']:.6f}",
        })

    return row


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
        "az_norm_win",
        "rg_norm_win",
        "candidate_z_percentile",
        "p_raw_soft",
        "az_support_win",
        "rg_support_win",
        "score_weight_preset",
        "score_percentile",
        "use_sector_balance",
        "raw_gate_threshold",
        "z_gate_threshold",
        "score_threshold",
        "candidate_count",
        "score_selected_count",
        "num_components_before_filter",
        "num_components_after_filter",
        "mean_component_size",
        "median_component_size",
        "mean_azimuth_span",
        "mean_range_span_bins",
        "mean_component_elongation",
        "mean_retained_raw_intensity",
        "mean_retained_z_local",
        "mean_retained_score",
        "mean_retained_range_m",
        "tiny_components_before_filter",
        "tiny_component_fraction_before_filter",
        "noise_proxy",
    ]

    with open(csv_path, "w", newline="", encoding="utf-8") as fobj:
        writer = csv.DictWriter(fobj, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def ranking_tuple(result, percentile_total, baseline_total):
    # Ranking logic:
    # 1) prefer low clutter proxy
    # 2) prefer recall gain over the clean percentile baseline
    # 3) penalize results that fail to reach the percentile baseline at all
    # 4) penalize drifting back toward the noisy V8 total-count regime
    # 5) use component span / elongation and mid/far detections as cheap geometry proxies
    # 6) do not chase KStrongestRaw total count directly because fixed-K count is not a stable target
    recall_gain = int(result["total_detections"]) - int(percentile_total)
    under_recall_penalty = max(0.0, float(percentile_total) - float(result["total_detections"])) / max(float(percentile_total), 1.0)
    baseline_penalty = max(0.0, float(result["total_detections"]) - 0.9 * float(baseline_total)) / max(float(baseline_total), 1.0)
    return (
        float(result["noise_proxy"]) + under_recall_penalty + baseline_penalty,
        -max(0, recall_gain),
        -float(result.get("mean_range_span_bins", 0.0)),
        -float(result.get("mean_component_elongation", 0.0)),
        -int(result.get("detections_160_350m", 0)) - int(result.get("detections_gt_350m", 0)),
        float(result["runtime_sec"]),
    )


def choose_best_result(results, percentile_total, baseline_total):
    return sorted(results, key=lambda item: ranking_tuple(item, percentile_total, baseline_total))[0]


def print_terminal_summary(all_results, baseline_results, percentile_results, kstrong_results):
    adaptive_results = [result for result in all_results if result["variant_name"] == "AdaptiveStructuralScoreRaw"]
    if not adaptive_results:
        return

    percentile_total = np.mean([result["total_detections"] for result in percentile_results])
    baseline_total = np.mean([result["total_detections"] for result in baseline_results])
    ranked = sorted(adaptive_results, key=lambda item: ranking_tuple(item, percentile_total, baseline_total))

    print("\n=== Best AdaptiveStructuralScoreRaw Settings ===")
    for rank, result in enumerate(ranked[:5], start=1):
        params = result["params"]
        gain = int(result["total_detections"]) - int(percentile_total)
        print(
            f"{rank}. norm=({params['az_norm_win']},{params['rg_norm_win']}), "
            f"gate=({params['candidate_z_percentile']:.0f},{params['p_raw_soft']:.1f}), "
            f"support=({params['az_support_win']},{params['rg_support_win']}), "
            f"preset={params['score_preset']}, sel={params['score_percentile']:.0f}%, "
            f"sector={int(bool(params['use_sector_balance']))} | "
            f"noise_proxy={result['noise_proxy']:.4f}, detections={result['total_detections']} (gain {gain:+d}), "
            f"mean_span_rg={result['mean_range_span_bins']:.1f}, mean_elong={result['mean_component_elongation']:.2f}, "
            f"mean_z={result['mean_retained_z_local']:.3f}, mean_score={result['mean_retained_score']:.3f}, "
            f"runtime={result['runtime_sec']:.4f}s"
        )

    best_result = ranked[0]
    print("\n=== Variant Comparison ===")
    print(
        f"Baseline_V8: avg_detections={np.mean([r['total_detections'] for r in baseline_results]):.2f}, "
        f"avg_runtime={np.mean([r['runtime_sec'] for r in baseline_results]):.4f}s, "
        f"avg_noise_proxy={np.mean([r['noise_proxy'] for r in baseline_results]):.4f}"
    )
    print(
        f"GlobalPercentileRaw: avg_detections={np.mean([r['total_detections'] for r in percentile_results]):.2f}, "
        f"avg_runtime={np.mean([r['runtime_sec'] for r in percentile_results]):.4f}s, "
        f"avg_noise_proxy={np.mean([r['noise_proxy'] for r in percentile_results]):.4f}"
    )
    print(
        f"KStrongestRaw (k={K_STRONGEST_K}): avg_detections={np.mean([r['total_detections'] for r in kstrong_results]):.2f}, "
        f"avg_runtime={np.mean([r['runtime_sec'] for r in kstrong_results]):.4f}s, "
        f"avg_noise_proxy={np.mean([r['noise_proxy'] for r in kstrong_results]):.4f}"
    )
    print(
        f"AdaptiveStructuralScoreRaw sweep: avg_detections={np.mean([r['total_detections'] for r in adaptive_results]):.2f}, "
        f"avg_runtime={np.mean([r['runtime_sec'] for r in adaptive_results]):.4f}s, "
        f"avg_noise_proxy={np.mean([r['noise_proxy'] for r in adaptive_results]):.4f}"
    )
    print(
        f"Best AdaptiveStructuralScoreRaw candidate: norm=({best_result['params']['az_norm_win']},{best_result['params']['rg_norm_win']}), "
        f"gate=({best_result['params']['candidate_z_percentile']:.0f},{best_result['params']['p_raw_soft']:.1f}), "
        f"support=({best_result['params']['az_support_win']},{best_result['params']['rg_support_win']}), "
        f"preset={best_result['params']['score_preset']}, sel={best_result['params']['score_percentile']:.0f}% | "
        f"detections={best_result['total_detections']}, near_center={best_result['detections_0_40m']}, "
        f"mean_range_span={best_result['mean_range_span_bins']:.1f}, mean_elong={best_result['mean_component_elongation']:.2f}, "
        f"mean_score={best_result['mean_retained_score']:.3f}, noise_proxy={best_result['noise_proxy']:.4f}"
    )


def main():
    files, frames = load_png_frames(
        INPUT_FOLDER,
        pattern=PNG_PATTERN,
        max_frames=MAX_FRAMES,
        transpose=TRANSPOSE_IMAGE,
    )
    if not frames:
        raise RuntimeError(f"No PNG files found in {INPUT_FOLDER}")

    csv_rows = []
    all_results = []
    baseline_results = []
    percentile_results = []
    kstrong_results = []
    stage_grid = adaptive_stage_grid()
    param_grid = adaptive_param_grid()

    print(f"[INFO] Running AdaptiveStructuralScoreRaw experiment on {len(frames)} frame(s)")
    print(f"[INFO] AdaptiveStructuralScoreRaw stage configurations: {len(stage_grid)}")
    print(f"[INFO] AdaptiveStructuralScoreRaw total parameter combinations: {len(param_grid)}")

    for frame_idx, (fpath, image) in enumerate(zip(files, frames), start=1):
        frame_name = os.path.basename(fpath)
        frame_stem = os.path.splitext(frame_name)[0]
        dirs = ensure_output_dirs(OUTPUT_FOLDER, frame_stem)
        print(f"[{frame_idx}/{len(frames)}] Processing {frame_name}")

        frame_ctx = prepare_frame_context(image)
        baseline_result = run_baseline_v8(image)
        percentile_result = run_global_percentile_raw(image, frame_ctx)
        kstrong_result = run_k_strongest_raw(image)

        baseline_results.append(baseline_result)
        percentile_results.append(percentile_result)
        kstrong_results.append(kstrong_result)
        all_results.extend([baseline_result, percentile_result, kstrong_result])
        csv_rows.append(result_to_csv_row(frame_name, baseline_result))
        csv_rows.append(result_to_csv_row(frame_name, percentile_result))
        csv_rows.append(result_to_csv_row(frame_name, kstrong_result))

        norm_cache = {}
        for norm_cfg in NORMALIZATION_CONFIGS:
            norm_key = (norm_cfg["az_norm_win"], norm_cfg["rg_norm_win"])
            if norm_key not in norm_cache:
                norm_cache[norm_key] = local_mean_std_maps(
                    frame_ctx["cleaned"],
                    az_win=norm_cfg["az_norm_win"],
                    rg_win=norm_cfg["rg_norm_win"],
                )

        stage_context_cache = {}
        for stage_cfg in stage_grid:
            stage_key = (
                stage_cfg["az_norm_win"],
                stage_cfg["rg_norm_win"],
                stage_cfg["candidate_z_percentile"],
                stage_cfg["p_raw_soft"],
                stage_cfg["az_support_win"],
                stage_cfg["rg_support_win"],
            )
            norm_key = (stage_cfg["az_norm_win"], stage_cfg["rg_norm_win"])
            stage_context_cache[stage_key] = build_stage_context(
                frame_ctx=frame_ctx,
                norm_maps=norm_cache[norm_key],
                stage_params=stage_cfg,
            )

        adaptive_results = []
        for params in param_grid:
            stage_key = (
                params["az_norm_win"],
                params["rg_norm_win"],
                params["candidate_z_percentile"],
                params["p_raw_soft"],
                params["az_support_win"],
                params["rg_support_win"],
            )
            result = run_adaptive_structural_score_raw(
                image=image,
                frame_ctx=frame_ctx,
                stage_ctx=stage_context_cache[stage_key],
                params=params,
            )
            adaptive_results.append(result)
            all_results.append(result)
            csv_rows.append(result_to_csv_row(frame_name, result))

        best_result = choose_best_result(
            adaptive_results,
            percentile_total=percentile_result["total_detections"],
            baseline_total=baseline_result["total_detections"],
        )

        plot_overlay(image, baseline_result["det_map"], f"Baseline_V8\n{frame_name}", os.path.join(dirs["frame"], "Baseline_V8_overlay.png"))
        plot_overlay(image, percentile_result["det_map"], f"GlobalPercentileRaw\n{frame_name}", os.path.join(dirs["frame"], "GlobalPercentileRaw_overlay.png"))
        plot_overlay(image, kstrong_result["det_map"], f"KStrongestRaw (k={K_STRONGEST_K})\n{frame_name}", os.path.join(dirs["frame"], "KStrongestRaw_overlay.png"))
        plot_overlay(image, best_result["det_map"], f"{format_variant_label(best_result)}\n{frame_name}", os.path.join(dirs["frame"], "AdaptiveStructuralScoreRaw_best_overlay.png"))
        plot_comparison(
            image,
            [baseline_result, percentile_result, kstrong_result, best_result],
            frame_name,
            os.path.join(dirs["frame"], "comparison_best.png"),
        )
        plot_histogram(
            best_result["raw_for_hist"],
            best_result["hist_thresholds_raw"],
            f"AdaptiveStructuralScoreRaw Raw Histogram\n{frame_name}",
            "Valid pixel intensity",
            os.path.join(dirs["histograms"], "AdaptiveStructuralScoreRaw_raw_hist.png"),
        )
        plot_histogram(
            best_result["z_for_hist"],
            best_result["hist_thresholds_z"],
            f"AdaptiveStructuralScoreRaw z_local Histogram\n{frame_name}",
            "z_local on valid pixels",
            os.path.join(dirs["histograms"], "AdaptiveStructuralScoreRaw_z_hist.png"),
        )
        plot_histogram(
            best_result["score_for_hist"],
            best_result["hist_thresholds_score"],
            f"AdaptiveStructuralScoreRaw Score Histogram\n{frame_name}",
            "final adaptive score on candidates",
            os.path.join(dirs["histograms"], "AdaptiveStructuralScoreRaw_score_hist.png"),
        )

        z_map_vis = best_result["dbg"]["z_local"].copy()
        z_map_vis[~frame_ctx["valid_mask_2d"]] = 0.0
        score_map_vis = best_result["dbg"]["score_map"].copy()
        score_map_vis[~frame_ctx["valid_mask_2d"]] = 0.0
        plot_scalar_map(
            z_map_vis,
            f"AdaptiveStructuralScoreRaw z_local Map\n{frame_name}",
            os.path.join(dirs["diagnostics"], "z_local_map.png"),
            cmap="viridis",
        )
        plot_scalar_map(
            score_map_vis,
            f"AdaptiveStructuralScoreRaw Score Map\n{frame_name}",
            os.path.join(dirs["diagnostics"], "score_map.png"),
            cmap="magma",
        )

    os.makedirs(OUTPUT_FOLDER, exist_ok=True)
    write_csv(os.path.join(OUTPUT_FOLDER, "summary.csv"), csv_rows)
    print_terminal_summary(all_results, baseline_results, percentile_results, kstrong_results)
    print(f"\nSaved outputs to {OUTPUT_FOLDER}")


if __name__ == "__main__":
    main()
