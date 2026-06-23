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

import mine as mine_mod


# ============================================================
# Experiment configuration
# ============================================================

INPUT_FOLDER = "./radar_png"
OUTPUT_FOLDER = "./experiment_outputs_component_sampling_audit"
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

# Current structure-first reference chosen from experiment_structure_driven_raw.py.
CURRENT_STRUCTURE_PARAMS = {
    "p_raw": 97.5,
    "az_support_win": 2,
    "rg_support_win": 10,
    "support_count_min": 3,
    "min_component_size_pixels": 6,
    "min_component_azimuth_span": 3,
    "min_component_range_span_bins": 6,
}

P_RAW_CANDIDATE_VALUES = [98.5, 99.0, 99.2]
COMPONENT_FILTER_CONFIGS = [
    {"min_component_size_pixels": 4, "min_component_azimuth_span": 2, "min_component_range_span_bins": 4},
    {"min_component_size_pixels": 6, "min_component_azimuth_span": 3, "min_component_range_span_bins": 6},
    {"min_component_size_pixels": 10, "min_component_azimuth_span": 5, "min_component_range_span_bins": 10},
]

SAMPLING_CONFIGS = [
    {
        "sampling_profile": "sparse",
        "small_component_keep_factor": 0.2,
        "medium_component_keep_factor": 0.3,
        "large_component_keep_factor": 0.5,
    },
    {
        "sampling_profile": "balanced",
        "small_component_keep_factor": 0.3,
        "medium_component_keep_factor": 0.5,
        "large_component_keep_factor": 0.7,
    },
    {
        "sampling_profile": "arc_preserve",
        "small_component_keep_factor": 0.2,
        "medium_component_keep_factor": 0.5,
        "large_component_keep_factor": 0.7,
    },
]

USE_LIGHT_SECTOR_BALANCE_VALUES = [False, True]

COMPONENT_CONNECT_AZ_RADIUS = 1
COMPONENT_CONNECT_RG_RADIUS = 4

THIN_AZIMUTH_STEP = 2
THIN_RANGE_STEP = 4
USE_SECTOR_QUOTA = True
NUM_SECTORS = 20
MAX_POINTS_PER_SECTOR = 28
LIGHT_SECTOR_NUM_SECTORS = 20
LIGHT_SECTOR_MAX_POINTS_PER_SECTOR = 40


# ============================================================
# IO and shared helpers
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


def ensure_output_dirs(base_dir, frame_stem):
    frame_dir = os.path.join(base_dir, frame_stem)
    dirs = {
        "base": base_dir,
        "frame": frame_dir,
        "histograms": os.path.join(frame_dir, "histograms"),
        "methods": os.path.join(frame_dir, "methods"),
    }
    for path in dirs.values():
        os.makedirs(path, exist_ok=True)
    return dirs


def ensure_method_dir(frame_dir, method_name):
    method_dir = os.path.join(frame_dir, "methods", method_name)
    os.makedirs(method_dir, exist_ok=True)
    return method_dir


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


def compute_point_statistics(det_map, raw_image):
    az_idx, rg_idx = np.where(det_map > 0)
    if az_idx.size == 0:
        return {
            "mean_retained_raw_intensity": 0.0,
            "mean_retained_range_m": 0.0,
        }
    return {
        "mean_retained_raw_intensity": float(np.mean(raw_image[az_idx, rg_idx])),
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
    }


def filter_components(mask, az_radius, rg_radius, min_size, min_az_span, min_rg_span):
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


def filter_components_with_list(mask, az_radius, rg_radius, min_size, min_az_span, min_rg_span):
    components = extract_connected_components(mask, az_radius, rg_radius)
    num_az = mask.shape[0]
    kept_mask = np.zeros_like(mask, dtype=bool)
    kept_components = []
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
            kept_components.append(component)
            kept_stats.append(stats)
            for az_idx, rg_idx in component:
                kept_mask[az_idx, rg_idx] = True

    total_pixels_before = int(sum(stats["pixel_count"] for stats in before_stats))
    return kept_mask, kept_components, {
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


def unwrap_azimuth_indices(indices, total_bins):
    idx = np.asarray(indices, dtype=np.float32)
    if idx.size == 0:
        return idx
    ref = idx[0]
    delta = idx - ref
    delta[delta > total_bins / 2.0] -= total_bins
    delta[delta < -total_bins / 2.0] += total_bins
    return ref + delta


def component_keep_count(stats, sampling_cfg):
    pixel_count = int(stats["pixel_count"])
    span_max = int(max(stats["azimuth_span"], stats["range_span_bins"]))

    if pixel_count <= 0:
        return 0

    if pixel_count < 20 and span_max < 12:
        factor = sampling_cfg["small_component_keep_factor"]
        min_keep = 3
        max_keep = 6
        ref_value = max(pixel_count, span_max)
    elif pixel_count < 80 and span_max < 40:
        factor = sampling_cfg["medium_component_keep_factor"]
        min_keep = 6
        max_keep = 12
        ref_value = max(span_max, int(np.ceil(0.35 * pixel_count)))
    else:
        factor = sampling_cfg["large_component_keep_factor"]
        min_keep = 12
        max_keep = 25
        ref_value = max(span_max, int(np.ceil(0.25 * pixel_count)))

    n_keep = int(np.ceil(factor * ref_value))
    n_keep = max(min_keep, n_keep)
    n_keep = min(max_keep, n_keep, pixel_count)
    return int(max(1, n_keep))


def sample_component_points(component_points, score_map, num_az, n_keep):
    if n_keep <= 0 or len(component_points) == 0:
        return []
    if n_keep >= len(component_points):
        return list(component_points)

    az_idx = np.array([p[0] for p in component_points], dtype=int)
    rg_idx = np.array([p[1] for p in component_points], dtype=int)

    az_unwrapped = unwrap_azimuth_indices(az_idx, num_az)
    coords = np.column_stack([az_unwrapped, rg_idx.astype(np.float32)])
    coords_centered = coords - coords.mean(axis=0, keepdims=True)

    if len(component_points) == 1:
        projection = np.zeros(1, dtype=np.float32)
    else:
        cov = coords_centered.T @ coords_centered / float(max(len(component_points) - 1, 1))
        eigvals, eigvecs = np.linalg.eigh(cov)
        principal_axis = eigvecs[:, int(np.argmax(eigvals))]
        projection = coords_centered @ principal_axis

    order = np.argsort(projection)
    bins = np.array_split(order, n_keep)
    sampled = []
    for idx_block in bins:
        if idx_block.size == 0:
            continue
        block_scores = score_map[az_idx[idx_block], rg_idx[idx_block]]
        best_local = int(idx_block[int(np.argmax(block_scores))])
        sampled.append((int(az_idx[best_local]), int(rg_idx[best_local])))

    return sampled


def component_aware_sample(filtered_mask, score_map, sampling_cfg):
    components = extract_connected_components(
        filtered_mask,
        COMPONENT_CONNECT_AZ_RADIUS,
        COMPONENT_CONNECT_RG_RADIUS,
    )
    det_map = np.zeros_like(filtered_mask, dtype=np.uint8)
    num_az = filtered_mask.shape[0]

    for component in components:
        stats = component_stats(component, num_az)
        n_keep = component_keep_count(stats, sampling_cfg)
        for az_idx, rg_idx in sample_component_points(component, score_map, num_az, n_keep):
            det_map[az_idx, rg_idx] = 1

    return det_map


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


def compute_noise_proxy(result):
    total = max(int(result["final_count"]), 1)
    near_fraction = float(result["detections_0_40m"]) / float(total)
    tiny_fraction = float(result.get("tiny_component_fraction_before_filter", 0.0))
    return near_fraction + 0.5 * tiny_fraction


def compute_stage_losses(candidate_count, filtered_count, final_count):
    candidate_count = max(int(candidate_count), 0)
    filtered_count = max(int(filtered_count), 0)
    final_count = max(int(final_count), 0)
    return {
        "candidate_count": candidate_count,
        "filtered_count": filtered_count,
        "final_count": final_count,
        "loss_candidate_to_filtered_frac": float(max(candidate_count - filtered_count, 0)) / float(max(candidate_count, 1)),
        "loss_filtered_to_final_frac": float(max(filtered_count - final_count, 0)) / float(max(filtered_count, 1)),
    }


def finalize_audit_result(variant_name, image, candidate_mask, filtered_mask, det_map, runtime_sec, params, dbg, component_info=None, raw_for_hist=None, hist_thresholds=None):
    result = {
        "variant_name": variant_name,
        "candidate_mask": candidate_mask.astype(bool),
        "filtered_mask": filtered_mask.astype(bool),
        "det_map": det_map.astype(np.uint8),
        "raw_for_hist": np.array([], dtype=np.float32) if raw_for_hist is None else raw_for_hist,
        "hist_thresholds": [] if hist_thresholds is None else hist_thresholds,
        "runtime_sec": float(runtime_sec),
        "params": dict(params),
        "dbg": dbg,
    }
    result.update(compute_stage_losses(candidate_mask.sum(), filtered_mask.sum(), det_map.sum()))
    result.update(compute_metrics(result["det_map"]))
    result.update(compute_point_statistics(result["det_map"], image))
    if component_info:
        result.update(component_info)
    result["noise_proxy"] = compute_noise_proxy(result)
    return result


def format_variant_label(result):
    if result["variant_name"] == "StructureDrivenRaw":
        params = result["params"]
        return (
            "StructureDrivenRaw\n"
            f"raw={params['p_raw']:.1f} support=({params['az_support_win']},{params['rg_support_win']},{params['support_count_min']})"
        )
    if result["variant_name"] == "ComponentAwareSamplingRaw":
        params = result["params"]
        return (
            "ComponentAwareSamplingRaw\n"
            f"cand={params['p_raw_candidate']:.1f} comp=({params['min_component_size_pixels']},"
            f"{params['min_component_azimuth_span']},{params['min_component_range_span_bins']})\n"
            f"sample={params['sampling_profile']} sector={int(bool(params['use_light_sector_balance']))}"
        )
    return result["variant_name"]


# ============================================================
# Variants
# ============================================================

def run_baseline_v8(image):
    t0 = time.time()
    final_det_map, dbg_final = mine_mod.fast_maritime_filter_v8(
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

    A, R = image.shape
    range_ctx = get_range_context(image.shape)
    valid_range = range_ctx["valid_range"]
    band_near = range_ctx["band_near"]
    band_mid = range_ctx["band_mid"]
    band_far = range_ctx["band_far"]
    band_very_far = range_ctx["band_very_far"]
    cleaned = dbg_final["cleaned"]
    residual2 = dbg_final["residual2"]
    valid_values = image[:, valid_range].reshape(-1)

    center = residual2[1:-1, 1:-1]
    up = residual2[:-2, 1:-1]
    down = residual2[2:, 1:-1]
    left = residual2[1:-1, :-2]
    right = residual2[1:-1, 2:]
    core_map = np.zeros((A, R), dtype=bool)
    core_map[1:-1, 1:-1] = (
        (center > up) &
        (center >= down) &
        (center > left) &
        (center >= right)
    )

    def apply_band(band_mask, q_res, q_raw):
        if not np.any(band_mask):
            return np.zeros((A, R), dtype=np.uint8)
        vals_res = residual2[:, band_mask]
        vals_res = vals_res[np.isfinite(vals_res)]
        thr_res = np.quantile(vals_res, q_res)

        vals_raw = cleaned[:, band_mask]
        vals_raw = vals_raw[np.isfinite(vals_raw)]
        thr_raw = np.quantile(vals_raw, q_raw)

        band_det = np.zeros((A, R), dtype=np.uint8)
        good = core_map & (residual2 > thr_res) & (cleaned > thr_raw)
        band_det[good] = 1
        band_det[:, ~band_mask] = 0
        return band_det

    candidate_mask = (
        apply_band(band_near, 0.998, 0.995) +
        apply_band(band_mid, 0.996, 0.985) +
        apply_band(band_far, 0.9965, 0.980) +
        apply_band(band_very_far, 0.997, 0.980)
    ) > 0

    filtered_mask = candidate_mask.astype(np.uint8)
    filtered_mask = apply_min_separation(filtered_mask, residual2, min_peak_separation=6).astype(bool)
    support_map = mine_mod.compute_soft_support(candidate_map=filtered_mask.astype(np.uint8), az_win=2, rg_drift=6)

    runtime = time.time() - t0
    dbg = dict(dbg_final)
    dbg.update({
        "candidate_mask": candidate_mask,
        "filtered_mask": filtered_mask,
        "support_map": support_map,
    })
    return finalize_audit_result(
        variant_name="Baseline_V8",
        image=image,
        candidate_mask=candidate_mask,
        filtered_mask=filtered_mask,
        det_map=final_det_map,
        runtime_sec=runtime,
        params={},
        dbg=dbg,
        component_info=None,
        raw_for_hist=valid_values,
        hist_thresholds=[],
    )


def run_global_percentile_raw(image):
    t0 = time.time()
    range_ctx = get_range_context(image.shape)
    cleaned, bad_spokes, spoke_dbg = apply_spoke_suppression(image, range_ctx["valid_range"])
    valid_values = cleaned[:, range_ctx["valid_range"]].reshape(-1)
    threshold = float(np.percentile(valid_values, GLOBAL_PERCENTILE_BASELINE))

    candidate_mask = np.zeros_like(image, dtype=bool)
    candidate_mask[:, range_ctx["valid_range"]] = cleaned[:, range_ctx["valid_range"]] > threshold
    filtered_mask = candidate_mask.copy()

    det_map = candidate_mask.astype(np.uint8)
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
    dbg = {
        "cleaned": cleaned,
        "bad_spokes": bad_spokes,
        "spoke_dbg": spoke_dbg,
        "candidate_mask": candidate_mask,
        "filtered_mask": filtered_mask,
    }
    return finalize_audit_result(
        variant_name="GlobalPercentileRaw",
        image=image,
        candidate_mask=candidate_mask,
        filtered_mask=filtered_mask,
        det_map=det_map,
        runtime_sec=runtime,
        params={},
        dbg=dbg,
        component_info=None,
        raw_for_hist=valid_values,
        hist_thresholds=[{"value": threshold, "label": f"global {GLOBAL_PERCENTILE_BASELINE:.1f}%", "color": "tab:red"}],
    )


def run_structure_driven_reference(image):
    params = dict(CURRENT_STRUCTURE_PARAMS)
    t0 = time.time()
    range_ctx = get_range_context(image.shape)
    cleaned, bad_spokes, spoke_dbg = apply_spoke_suppression(image, range_ctx["valid_range"])
    valid_values = cleaned[:, range_ctx["valid_range"]].reshape(-1)
    t_raw = float(np.percentile(valid_values, params["p_raw"]))

    candidate_mask = np.zeros_like(image, dtype=bool)
    candidate_mask[:, range_ctx["valid_range"]] = cleaned[:, range_ctx["valid_range"]] > t_raw

    neighbor_counts = rectangular_neighbor_count(
        candidate_mask,
        params["az_support_win"],
        params["rg_support_win"],
    )
    connected_mask = candidate_mask & ((neighbor_counts - candidate_mask.astype(np.int32)) >= params["support_count_min"])

    filtered_mask, component_info = filter_components(
        mask=connected_mask,
        az_radius=params["az_support_win"],
        rg_radius=params["rg_support_win"],
        min_size=params["min_component_size_pixels"],
        min_az_span=params["min_component_azimuth_span"],
        min_rg_span=params["min_component_range_span_bins"],
    )

    det_map = thin_mask_by_blocks(
        mask=filtered_mask,
        score_map=cleaned,
        az_step=THIN_AZIMUTH_STEP,
        rg_step=THIN_RANGE_STEP,
    )
    if USE_SECTOR_QUOTA:
        det_map = apply_sector_quota(
            det_map,
            cleaned,
            range_ctx["valid_range"],
            num_sectors=NUM_SECTORS,
            max_points_per_sector=MAX_POINTS_PER_SECTOR,
        )

    runtime = time.time() - t0
    dbg = {
        "cleaned": cleaned,
        "bad_spokes": bad_spokes,
        "spoke_dbg": spoke_dbg,
        "candidate_mask": candidate_mask,
        "connected_mask": connected_mask,
        "filtered_mask": filtered_mask,
        "neighbor_counts": neighbor_counts,
    }
    return finalize_audit_result(
        variant_name="StructureDrivenRaw",
        image=image,
        candidate_mask=candidate_mask,
        filtered_mask=filtered_mask,
        det_map=det_map,
        runtime_sec=runtime,
        params=params,
        dbg=dbg,
        component_info=component_info,
        raw_for_hist=valid_values,
        hist_thresholds=[{"value": t_raw, "label": f"raw {params['p_raw']:.1f}%", "color": "tab:blue"}],
    )


def run_component_aware_sampling_raw(image, params):
    t0 = time.time()
    range_ctx = get_range_context(image.shape)
    cleaned, bad_spokes, spoke_dbg = apply_spoke_suppression(image, range_ctx["valid_range"])
    valid_values = cleaned[:, range_ctx["valid_range"]].reshape(-1)
    t_raw = float(np.percentile(valid_values, params["p_raw_candidate"]))

    candidate_mask = np.zeros_like(image, dtype=bool)
    candidate_mask[:, range_ctx["valid_range"]] = cleaned[:, range_ctx["valid_range"]] > t_raw

    filtered_mask, kept_components, component_info = filter_components_with_list(
        mask=candidate_mask,
        az_radius=COMPONENT_CONNECT_AZ_RADIUS,
        rg_radius=COMPONENT_CONNECT_RG_RADIUS,
        min_size=params["min_component_size_pixels"],
        min_az_span=params["min_component_azimuth_span"],
        min_rg_span=params["min_component_range_span_bins"],
    )

    det_map = component_aware_sample(filtered_mask, cleaned, params)
    if params["use_light_sector_balance"]:
        det_map = apply_sector_quota(
            det_map,
            cleaned,
            range_ctx["valid_range"],
            num_sectors=LIGHT_SECTOR_NUM_SECTORS,
            max_points_per_sector=LIGHT_SECTOR_MAX_POINTS_PER_SECTOR,
        )

    runtime = time.time() - t0
    dbg = {
        "cleaned": cleaned,
        "bad_spokes": bad_spokes,
        "spoke_dbg": spoke_dbg,
        "candidate_mask": candidate_mask,
        "filtered_mask": filtered_mask,
        "kept_components": kept_components,
    }
    return finalize_audit_result(
        variant_name="ComponentAwareSamplingRaw",
        image=image,
        candidate_mask=candidate_mask,
        filtered_mask=filtered_mask,
        det_map=det_map,
        runtime_sec=runtime,
        params=params,
        dbg=dbg,
        component_info=component_info,
        raw_for_hist=valid_values,
        hist_thresholds=[{"value": t_raw, "label": f"candidate {params['p_raw_candidate']:.1f}%", "color": "tab:purple"}],
    )


# ============================================================
# Plotting
# ============================================================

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

    fig.suptitle(f"StructureDrivenRaw comparison: {frame_name}")
    plt.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


# ============================================================
# CSV and ranking
# ============================================================

def component_sampling_param_grid():
    grid = []
    for p_raw_candidate, comp_cfg, sampling_cfg, use_light_sector_balance in product(
        P_RAW_CANDIDATE_VALUES,
        COMPONENT_FILTER_CONFIGS,
        SAMPLING_CONFIGS,
        USE_LIGHT_SECTOR_BALANCE_VALUES,
    ):
        grid.append({
            "p_raw_candidate": float(p_raw_candidate),
            **comp_cfg,
            **sampling_cfg,
            "use_light_sector_balance": bool(use_light_sector_balance),
        })
    return grid


def result_to_csv_row(frame_name, result):
    row = {
        "frame_name": frame_name,
        "variant_name": result["variant_name"],
        "runtime_sec": f"{result['runtime_sec']:.6f}",
        "candidate_count": result["candidate_count"],
        "filtered_count": result["filtered_count"],
        "final_count": result["final_count"],
        "detections_0_40m": result["detections_0_40m"],
        "detections_40_160m": result["detections_40_160m"],
        "detections_160_350m": result["detections_160_350m"],
        "detections_gt_350m": result["detections_gt_350m"],
        "p_raw_candidate": "",
        "min_component_size_pixels": "",
        "min_component_azimuth_span": "",
        "min_component_range_span_bins": "",
        "sampling_profile": "",
        "small_component_keep_factor": "",
        "medium_component_keep_factor": "",
        "large_component_keep_factor": "",
        "use_light_sector_balance": "",
        "num_components_before_filter": "",
        "num_components_after_filter": "",
        "mean_component_size": "",
        "median_component_size": "",
        "mean_component_azimuth_span": "",
        "mean_range_span_bins": "",
        "mean_retained_raw_intensity": f"{result['mean_retained_raw_intensity']:.6f}",
        "mean_retained_range_m": f"{result['mean_retained_range_m']:.6f}",
        "tiny_components_before_filter": "",
        "tiny_component_fraction_before_filter": "",
        "loss_candidate_to_filtered_frac": f"{result['loss_candidate_to_filtered_frac']:.6f}",
        "loss_filtered_to_final_frac": f"{result['loss_filtered_to_final_frac']:.6f}",
        "noise_proxy": f"{result['noise_proxy']:.6f}",
    }

    if result["variant_name"] in {"StructureDrivenRaw", "ComponentAwareSamplingRaw"}:
        row.update({
            "min_component_size_pixels": result["params"]["min_component_size_pixels"],
            "min_component_azimuth_span": result["params"]["min_component_azimuth_span"],
            "min_component_range_span_bins": result["params"]["min_component_range_span_bins"],
            "num_components_before_filter": result["num_components_before_filter"],
            "num_components_after_filter": result["num_components_after_filter"],
            "mean_component_size": f"{result['mean_component_size']:.6f}",
            "median_component_size": f"{result['median_component_size']:.6f}",
            "mean_component_azimuth_span": f"{result['mean_azimuth_span']:.6f}",
            "mean_range_span_bins": f"{result['mean_range_span_bins']:.6f}",
            "tiny_components_before_filter": result["tiny_components_before_filter"],
            "tiny_component_fraction_before_filter": f"{result['tiny_component_fraction_before_filter']:.6f}",
        })
    if result["variant_name"] == "ComponentAwareSamplingRaw":
        row.update({
            "p_raw_candidate": f"{result['params']['p_raw_candidate']:.1f}",
            "sampling_profile": result["params"]["sampling_profile"],
            "small_component_keep_factor": f"{result['params']['small_component_keep_factor']:.2f}",
            "medium_component_keep_factor": f"{result['params']['medium_component_keep_factor']:.2f}",
            "large_component_keep_factor": f"{result['params']['large_component_keep_factor']:.2f}",
            "use_light_sector_balance": int(bool(result["params"]["use_light_sector_balance"])),
        })
    return row


def write_csv(csv_path, rows):
    fieldnames = [
        "frame_name",
        "variant_name",
        "runtime_sec",
        "candidate_count",
        "filtered_count",
        "final_count",
        "detections_0_40m",
        "detections_40_160m",
        "detections_160_350m",
        "detections_gt_350m",
        "p_raw_candidate",
        "min_component_size_pixels",
        "min_component_azimuth_span",
        "min_component_range_span_bins",
        "sampling_profile",
        "small_component_keep_factor",
        "medium_component_keep_factor",
        "large_component_keep_factor",
        "use_light_sector_balance",
        "num_components_before_filter",
        "num_components_after_filter",
        "mean_component_size",
        "median_component_size",
        "mean_component_azimuth_span",
        "mean_range_span_bins",
        "mean_retained_raw_intensity",
        "mean_retained_range_m",
        "tiny_components_before_filter",
        "tiny_component_fraction_before_filter",
        "loss_candidate_to_filtered_frac",
        "loss_filtered_to_final_frac",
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
    # 3) penalize results that still finish sparser than the percentile baseline
    # 4) penalize drifting back toward the noisy V8 count regime
    # 5) prefer lower filtered-to-final loss so long components survive sampling
    # 6) prefer larger mean range span as a simple continuity proxy
    recall_gain = int(result["final_count"]) - int(percentile_total)
    under_recall_penalty = max(0.0, float(percentile_total) - float(result["final_count"])) / max(float(percentile_total), 1.0)
    baseline_penalty = max(0.0, float(result["final_count"]) - 0.9 * float(baseline_total)) / max(float(baseline_total), 1.0)
    return (
        float(result["noise_proxy"]) + under_recall_penalty + baseline_penalty,
        -max(0, recall_gain),
        float(result["loss_filtered_to_final_frac"]),
        -float(result.get("mean_range_span_bins", 0.0)),
        float(result["runtime_sec"]),
    )


def choose_best_result(results, percentile_total, baseline_total):
    return sorted(results, key=lambda item: ranking_tuple(item, percentile_total, baseline_total))[0]


def print_terminal_summary(all_results, baseline_results, percentile_results):
    structure_results = [result for result in all_results if result["variant_name"] == "StructureDrivenRaw"]
    sampling_results = [result for result in all_results if result["variant_name"] == "ComponentAwareSamplingRaw"]
    if not sampling_results:
        return

    percentile_total = np.mean([result["final_count"] for result in percentile_results])
    baseline_total = np.mean([result["final_count"] for result in baseline_results])
    ranked = sorted(sampling_results, key=lambda item: ranking_tuple(item, percentile_total, baseline_total))

    print("\n=== Sparsity Audit ===")
    method_groups = [
        ("Baseline_V8", baseline_results),
        ("GlobalPercentileRaw", percentile_results),
        ("StructureDrivenRaw", structure_results),
        ("ComponentAwareSamplingRaw", sampling_results),
    ]
    for method_name, method_results in method_groups:
        if not method_results:
            continue
        cand_loss = np.mean([r["loss_candidate_to_filtered_frac"] for r in method_results])
        final_loss = np.mean([r["loss_filtered_to_final_frac"] for r in method_results])
        dominant = "sampling" if final_loss > cand_loss else "filtering"
        print(
            f"{method_name}: avg_candidate={np.mean([r['candidate_count'] for r in method_results]):.1f}, "
            f"avg_filtered={np.mean([r['filtered_count'] for r in method_results]):.1f}, "
            f"avg_final={np.mean([r['final_count'] for r in method_results]):.1f}, "
            f"loss A->B={cand_loss:.3f}, loss B->C={final_loss:.3f}, dominant={dominant}"
        )

    print("\n=== Best ComponentAwareSamplingRaw Settings ===")
    for rank, result in enumerate(ranked[:5], start=1):
        params = result["params"]
        gain = int(result["final_count"]) - int(percentile_total)
        print(
            f"{rank}. cand={params['p_raw_candidate']:.1f}, "
            f"comp=({params['min_component_size_pixels']},{params['min_component_azimuth_span']},{params['min_component_range_span_bins']}), "
            f"sample={params['sampling_profile']}, sector={int(bool(params['use_light_sector_balance']))} | "
            f"noise_proxy={result['noise_proxy']:.4f}, final={result['final_count']} (gain {gain:+d}), "
            f"loss B->C={result['loss_filtered_to_final_frac']:.3f}, mean_span_rg={result['mean_range_span_bins']:.1f}, "
            f"runtime={result['runtime_sec']:.4f}s"
        )

    best_result = ranked[0]
    print("\n=== Variant Comparison ===")
    print(
        f"Baseline_V8: avg_final={np.mean([r['final_count'] for r in baseline_results]):.2f}, "
        f"avg_runtime={np.mean([r['runtime_sec'] for r in baseline_results]):.4f}s, "
        f"avg_noise_proxy={np.mean([r['noise_proxy'] for r in baseline_results]):.4f}"
    )
    print(
        f"GlobalPercentileRaw: avg_final={np.mean([r['final_count'] for r in percentile_results]):.2f}, "
        f"avg_runtime={np.mean([r['runtime_sec'] for r in percentile_results]):.4f}s, "
        f"avg_noise_proxy={np.mean([r['noise_proxy'] for r in percentile_results]):.4f}"
    )
    print(
        f"StructureDrivenRaw: avg_final={np.mean([r['final_count'] for r in structure_results]):.2f}, "
        f"avg_runtime={np.mean([r['runtime_sec'] for r in structure_results]):.4f}s, "
        f"avg_noise_proxy={np.mean([r['noise_proxy'] for r in structure_results]):.4f}"
    )
    print(
        f"ComponentAwareSamplingRaw sweep: avg_final={np.mean([r['final_count'] for r in sampling_results]):.2f}, "
        f"avg_runtime={np.mean([r['runtime_sec'] for r in sampling_results]):.4f}s, "
        f"avg_noise_proxy={np.mean([r['noise_proxy'] for r in sampling_results]):.4f}"
    )
    print(
        f"Best ComponentAwareSamplingRaw candidate: cand={best_result['params']['p_raw_candidate']:.1f}, "
        f"sample={best_result['params']['sampling_profile']}, sector={int(bool(best_result['params']['use_light_sector_balance']))} | "
        f"candidate={best_result['candidate_count']}, filtered={best_result['filtered_count']}, final={best_result['final_count']}, "
        f"near_center={best_result['detections_0_40m']}, mean_range_span={best_result['mean_range_span_bins']:.1f}, "
        f"loss A->B={best_result['loss_candidate_to_filtered_frac']:.3f}, loss B->C={best_result['loss_filtered_to_final_frac']:.3f}, "
        f"noise_proxy={best_result['noise_proxy']:.4f}"
    )


# ============================================================
# Main
# ============================================================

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
    structure_results_all = []
    param_grid = component_sampling_param_grid()

    print(f"[INFO] Running ComponentAwareSamplingRaw audit on {len(frames)} frame(s)")
    print("[INFO] Current structure-first reference: experiment_structure_driven_raw.py / run_structure_driven_raw logic")
    print(f"[INFO] ComponentAwareSamplingRaw parameter combinations: {len(param_grid)}")

    for frame_idx, (fpath, image) in enumerate(zip(files, frames), start=1):
        frame_name = os.path.basename(fpath)
        frame_stem = os.path.splitext(frame_name)[0]
        dirs = ensure_output_dirs(OUTPUT_FOLDER, frame_stem)
        print(f"[{frame_idx}/{len(frames)}] Processing {frame_name}")

        baseline_result = run_baseline_v8(image)
        percentile_result = run_global_percentile_raw(image)
        structure_result = run_structure_driven_reference(image)
        baseline_results.append(baseline_result)
        percentile_results.append(percentile_result)
        structure_results_all.append(structure_result)
        all_results.extend([baseline_result, percentile_result, structure_result])
        csv_rows.append(result_to_csv_row(frame_name, baseline_result))
        csv_rows.append(result_to_csv_row(frame_name, percentile_result))
        csv_rows.append(result_to_csv_row(frame_name, structure_result))

        sampling_results = []
        for params in param_grid:
            result = run_component_aware_sampling_raw(image, params)
            sampling_results.append(result)
            all_results.append(result)
            csv_rows.append(result_to_csv_row(frame_name, result))

        best_result = choose_best_result(
            sampling_results,
            percentile_total=percentile_result["final_count"],
            baseline_total=baseline_result["final_count"],
        )

        stage_results = [baseline_result, percentile_result, structure_result, best_result]
        for stage_result in stage_results:
            method_dir = ensure_method_dir(dirs["frame"], stage_result["variant_name"])
            plot_overlay(
                image,
                stage_result["candidate_mask"].astype(np.uint8),
                f"{format_variant_label(stage_result)}\nCandidate Mask\n{frame_name}",
                os.path.join(method_dir, "candidate_overlay.png"),
            )
            plot_overlay(
                image,
                stage_result["filtered_mask"].astype(np.uint8),
                f"{format_variant_label(stage_result)}\nFiltered Mask\n{frame_name}",
                os.path.join(method_dir, "filtered_overlay.png"),
            )
            plot_overlay(
                image,
                stage_result["det_map"],
                f"{format_variant_label(stage_result)}\nFinal Det Map\n{frame_name}",
                os.path.join(method_dir, "final_overlay.png"),
            )

        plot_comparison(
            image,
            [baseline_result, percentile_result, structure_result, best_result],
            frame_name,
            os.path.join(dirs["frame"], "comparison_best.png"),
        )
        plot_histogram(
            best_result["raw_for_hist"],
            best_result["hist_thresholds"],
            f"ComponentAwareSamplingRaw Candidate Histogram\n{frame_name}",
            "Valid pixel intensity",
            os.path.join(dirs["histograms"], "ComponentAwareSamplingRaw_raw_hist.png"),
        )

    os.makedirs(OUTPUT_FOLDER, exist_ok=True)
    write_csv(os.path.join(OUTPUT_FOLDER, "summary.csv"), csv_rows)
    print_terminal_summary(all_results, baseline_results, percentile_results)
    print(f"\nSaved outputs to {OUTPUT_FOLDER}")


if __name__ == "__main__":
    main()
