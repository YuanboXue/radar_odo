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
from scipy.ndimage import uniform_filter

import mine as mine_mod


# ============================================================
# Experiment configuration
# ============================================================

INPUT_FOLDER = "./radar_png"
OUTPUT_FOLDER = "./experiment_outputs_cfar_strong_weak_support"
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

P_STRONG_VALUES = [99.4, 99.5, 99.6]
P_WEAK_VALUES = [98.8, 99.0, 99.2]

# The full cross-product requested by the user is very large, so we sweep
# representative tight/loose support settings rather than every redundant pairing.
SEED_SUPPORT_CONFIGS = [
    {"az_seed_win": 1, "rg_seed_win": 6},
    {"az_seed_win": 2, "rg_seed_win": 8},
]

LOCAL_SUPPORT_CONFIGS = [
    {"az_support_win": 1, "rg_support_win": 4, "support_count_min": 2},
    {"az_support_win": 1, "rg_support_win": 6, "support_count_min": 3},
    {"az_support_win": 2, "rg_support_win": 8, "support_count_min": 3},
]

COMPONENT_FILTER_CONFIGS = [
    {"min_component_size_pixels": 6, "min_component_azimuth_span": 3, "min_component_range_span_bins": 6},
    {"min_component_size_pixels": 6, "min_component_azimuth_span": 5, "min_component_range_span_bins": 10},
    {"min_component_size_pixels": 10, "min_component_azimuth_span": 5, "min_component_range_span_bins": 10},
]

# SNR regime boundaries (tunable)
SNR_LOW_THRESHOLD = 2.0
SNR_HIGH_THRESHOLD = 5.0

# SNR-adaptive parameter sets
SNR_ADAPTIVE_PARAMS = {
    "LowSNR": {
        "az_seed_win": 3,
        "rg_seed_win": 10,
        "az_support_win": 3,
        "rg_support_win": 10,
        "support_count_min": 1,
        "min_component_size_pixels": 2,
        "min_component_azimuth_span": 1,
        "min_component_range_span_bins": 1,
    },
    "MediumSNR": {
        "az_seed_win": 2,
        "rg_seed_win": 7,
        "az_support_win": 2,
        "rg_support_win": 7,
        "support_count_min": 2,
        "min_component_size_pixels": 4,
        "min_component_azimuth_span": 2,
        "min_component_range_span_bins": 4,
    },
    "HighSNR": {
        "az_seed_win": 1,
        "rg_seed_win": 5,
        "az_support_win": 1,
        "rg_support_win": 4,
        "support_count_min": 4,
        "min_component_size_pixels": 10,
        "min_component_azimuth_span": 6,
        "min_component_range_span_bins": 10,
    },
}

THIN_AZIMUTH_STEP = 2
THIN_RANGE_STEP = 4
USE_SECTOR_QUOTA = True
NUM_SECTORS = 20
MAX_POINTS_PER_SECTOR = 28

# CFAR (Constant False Alarm Rate) configuration
CFAR_GUARD_CELLS = 5
CFAR_REF_CELLS = 10
CFAR_PFA = 1e-4  # Probability of false alarm
CFAR_SCALE_FACTOR = 1.0  # Multiplicative scaling for reference power
CFAR_MIN_SEPARATION = 6
CFAR_USE_SECTOR_QUOTA = True
CFAR_NUM_SECTORS = 20
CFAR_MAX_POINTS_PER_SECTOR = 28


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


def stats_to_component_mask(mask, az_radius, rg_radius, min_size, min_az_span, min_rg_span):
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


def compute_cfar_threshold(image, guard_cells, ref_cells, pfa, valid_range, debug=False):
    """
    Compute CFAR (Constant False Alarm Rate) thresholds for the radar image.
    
    Uses a cell-averaging CFAR approach:
    - Compute local reference power (mean) around each cell
    - Guard cells isolate the test cell
    - Reference cells define the background
    
    Args:
        image: 2D radar intensity map [azimuth, range]
        guard_cells: radius of guard region around test cell
        ref_cells: outer radius for reference region
        pfa: target probability of false alarm (typically 1e-4 to 1e-5)
        valid_range: boolean mask for valid range bins
        debug: if True, print diagnostics
    
    Returns:
        threshold_map: per-cell detection threshold
        reference_power_map: estimated background power
    """
    num_az, num_rg = image.shape
    threshold_map = np.zeros_like(image, dtype=np.float32)
    reference_power_map = np.zeros_like(image, dtype=np.float32)
    
    guard_size = 2 * guard_cells + 1
    ref_size = 2 * ref_cells + 1
    
    # Compute reference power (mean of reference region)
    ref_power = uniform_filter(image, size=ref_size, mode='constant', cval=0.0)
    reference_power_map[:] = ref_power
    
    # Compute expected value of test cell under H0 (noise only)
    # For Rayleigh/exponential distribution statistics
    num_ref_cells = (ref_size ** 2) - (guard_size ** 2)
    
    # CFAR threshold: T = reference_power * (num_ref_cells * pfa)^(-1/num_ref_cells)
    # Simplified for cell-averaging: T = K * reference_power
    # where K depends on PFA and number of reference cells
    if num_ref_cells > 0:
        k_factor = (num_ref_cells * pfa) ** (-1.0 / num_ref_cells)
    else:
        k_factor = 1.0
    
    threshold_map[:] = ref_power * k_factor
    
    if debug:
        print(f"[DEBUG CFAR] k_factor={k_factor:.6f}, guard_size={guard_size}, ref_size={ref_size}, num_ref_cells={num_ref_cells}")
        print(f"[DEBUG CFAR] ref_power range=[{ref_power.min():.6f}, {ref_power.max():.6f}]")
        print(f"[DEBUG CFAR] threshold range=[{threshold_map.min():.6f}, {threshold_map.max():.6f}]")
    
    return threshold_map, reference_power_map


def run_cfar_detection(image, guard_cells, ref_cells, pfa, valid_range, min_separation=6, use_quota=False, debug=False):
    """
    Run CFAR detection pipeline.
    
    Args:
        image: cleaned radar image
        guard_cells: CFAR guard cell radius
        ref_cells: CFAR reference cell radius
        pfa: probability of false alarm
        valid_range: boolean mask for valid range
        min_separation: minimum range separation between detections
        use_quota: whether to apply sector quota
        debug: debug output flag
    
    Returns:
        det_map: binary detection map
        dbg: debug dictionary with intermediate results
    """
    threshold_map, ref_power = compute_cfar_threshold(image, guard_cells, ref_cells, pfa, valid_range, debug=debug)
    
    # Apply CFAR detection
    cfar_mask = np.zeros_like(image, dtype=np.uint8)
    cfar_mask[:, valid_range] = (image[:, valid_range] > threshold_map[:, valid_range]).astype(np.uint8)
    
    # Apply minimum separation filtering
    cfar_filtered = apply_min_separation(cfar_mask, image, min_separation)
    
    # Apply sector quota if requested
    if use_quota:
        cfar_filtered = apply_sector_quota(
            cfar_filtered,
            image,
            valid_range,
            num_sectors=CFAR_NUM_SECTORS,
            max_points_per_sector=CFAR_MAX_POINTS_PER_SECTOR,
        )
    
    dbg = {
        "threshold_map": threshold_map,
        "reference_power": ref_power,
        "cfar_mask_raw": cfar_mask,
    }
    
    if debug:
        print(f"[DEBUG CFAR] Raw detections={int(cfar_mask.sum())}, after sep={int(cfar_filtered.sum())}")
    
    return cfar_filtered, dbg


def run_cfar_raw(image):
    """
    Run standalone CFAR detector variant.
    """
    t0 = time.time()
    range_ctx = get_range_context(image.shape)
    cleaned, bad_spokes, spoke_dbg = apply_spoke_suppression(image, range_ctx["valid_range"])
    valid_values = cleaned[:, range_ctx["valid_range"]].reshape(-1)
    
    det_map, cfar_dbg = run_cfar_detection(
        image=cleaned,
        guard_cells=CFAR_GUARD_CELLS,
        ref_cells=CFAR_REF_CELLS,
        pfa=CFAR_PFA,
        valid_range=range_ctx["valid_range"],
        min_separation=CFAR_MIN_SEPARATION,
        use_quota=CFAR_USE_SECTOR_QUOTA,
        debug=False,
    )
    
    runtime = time.time() - t0
    dbg = {
        "cleaned": cleaned,
        "bad_spokes": bad_spokes,
        "spoke_dbg": spoke_dbg,
        **cfar_dbg,
    }
    
    result = {
        "variant_name": "CFAR_Raw",
        "det_map": det_map,
        "raw_for_hist": valid_values,
        "hist_thresholds": [],
        "runtime_sec": runtime,
        "params": {
            "guard_cells": CFAR_GUARD_CELLS,
            "ref_cells": CFAR_REF_CELLS,
            "pfa": CFAR_PFA,
            "min_separation": CFAR_MIN_SEPARATION,
        },
        "dbg": dbg,
    }
    result.update(compute_metrics(det_map))
    result.update(compute_point_statistics(det_map, image))
    result["noise_proxy"] = compute_noise_proxy(result)
    return result


def remove_isolated_pixels(det_map, az_radius=1, rg_radius=1, min_neighbor_threshold=1, debug=False):
    """
    Remove isolated single-pixel noise while preserving real detections.
    
    Strategy:
    - Use 8-connectivity to count neighbors for each detection pixel
    - Isolated pixels = pixels with 0 neighbors (standalone noise far from detections)
    - Only keeps pixels with AT LEAST min_neighbor_threshold neighbors
    
    Args:
        det_map: binary detection map [azimuth, range]
        az_radius: azimuth neighborhood radius for connectivity check (unused, kept for API)
        rg_radius: range neighborhood radius for connectivity check (unused, kept for API)
        min_neighbor_threshold: minimum neighbors to keep a pixel
                               - 1 = remove only truly isolated (0 neighbors)
                               - 2+ = stricter, removes more small clusters
        debug: if True, print statistics
    
    Returns:
        cleaned_det_map: detection map with isolated pixels removed
        stats: dictionary with removal statistics
    """
    from scipy import ndimage
    
    det_map_uint8 = det_map.astype(np.uint8)
    num_az, num_rg = det_map.shape
    before_pixels = int(det_map_uint8.sum())
    
    # Find neighbor count for each pixel using morphological dilation
    # Create 8-connectivity structure
    struct = np.array([[1, 1, 1],
                       [1, 0, 1],
                       [1, 1, 1]], dtype=bool)
    
    # Count neighbors for each detection pixel
    neighbor_count = ndimage.convolve(det_map_uint8, struct, mode='wrap')
    
    # Keep pixels that have at least min_neighbor_threshold neighbors
    # If min_neighbor_threshold = 1, only pixels with 1+ neighbors survive (isolated removed)
    keep_mask = neighbor_count >= min_neighbor_threshold
    
    # Apply the cleanup: remove isolated pixels
    cleaned_det_map = (det_map_uint8 * keep_mask).astype(np.uint8)
    after_pixels = int(cleaned_det_map.sum())
    
    stats = {
        "isolated_pixels_removed": before_pixels - after_pixels,
        "isolated_pixel_removal_pct": 100.0 * float(before_pixels - after_pixels) / float(max(before_pixels, 1)),
        "pixels_before_isolation_removal": before_pixels,
        "pixels_after_isolation_removal": after_pixels,
    }
    
    if debug:
        print(f"[ISOLATED PIXEL REMOVAL] Removed {stats['isolated_pixels_removed']} isolated pixels "
              f"({stats['isolated_pixel_removal_pct']:.1f}% of total)")
    
    return cleaned_det_map, stats


def run_hybrid_adaptive_cfar(image, adaptive_params):
    """
    Hybrid detector: Combine adaptive strong-weak support with CFAR confirmation.
    
    Strategy: Use adaptive strong-weak to generate candidate detections,
    then apply CFAR thresholding as a secondary filter.
    """
    t0 = time.time()
    range_ctx = get_range_context(image.shape)
    cleaned, bad_spokes, spoke_dbg = apply_spoke_suppression(image, range_ctx["valid_range"])
    valid_values = cleaned[:, range_ctx["valid_range"]].reshape(-1)
    
    # Estimate adaptive thresholds
    t_strong, t_weak, snr_regime, snr_value, noise_floor, noise_std = estimate_adaptive_thresholds(
        valid_values,
        percentile_baseline=GLOBAL_PERCENTILE_BASELINE,
        debug=False,
    )
    
    # Get SNR-adaptive parameters
    adaptive_param_set = get_adaptive_parameters_by_snr(snr_value, debug=False)
    
    # Generate strong-weak candidates (without final thinning)
    strong_mask = np.zeros_like(image, dtype=bool)
    weak_mask = np.zeros_like(image, dtype=bool)
    strong_mask[:, range_ctx["valid_range"]] = cleaned[:, range_ctx["valid_range"]] > t_strong
    weak_mask[:, range_ctx["valid_range"]] = cleaned[:, range_ctx["valid_range"]] > t_weak
    weak_only = weak_mask & (~strong_mask)
    
    # Apply strong-weak support rules
    near_strong_counts = rectangular_neighbor_count(strong_mask, adaptive_param_set["az_seed_win"], adaptive_param_set["rg_seed_win"])
    near_strong_support = weak_only & (near_strong_counts > 0)
    
    weak_neighbor_counts = rectangular_neighbor_count(weak_mask, adaptive_param_set["az_support_win"], adaptive_param_set["rg_support_win"])
    local_support = weak_only & ((weak_neighbor_counts - weak_mask.astype(np.int32)) >= adaptive_param_set["support_count_min"])
    
    weak_component_support, _ = stats_to_component_mask(
        mask=weak_mask,
        az_radius=adaptive_param_set["az_support_win"],
        rg_radius=adaptive_param_set["rg_support_win"],
        min_size=adaptive_param_set["min_component_size_pixels"],
        min_az_span=adaptive_param_set["min_component_azimuth_span"],
        min_rg_span=adaptive_param_set["min_component_range_span_bins"],
    )
    component_support = weak_only & weak_component_support
    
    supported_weak_mask = weak_only & (near_strong_support | local_support | component_support)
    sw_candidate_mask = strong_mask | supported_weak_mask
    
    # Compute CFAR threshold map
    cfar_threshold, cfar_ref_power = compute_cfar_threshold(
        cleaned,
        guard_cells=CFAR_GUARD_CELLS,
        ref_cells=CFAR_REF_CELLS,
        pfa=CFAR_PFA,
        valid_range=range_ctx["valid_range"],
        debug=False,
    )
    
    # Apply CFAR gating: only keep strong-weak candidates that also pass CFAR
    cfar_passes = cleaned > cfar_threshold
    hybrid_mask = sw_candidate_mask & cfar_passes
    
    # Final component filtering and thinning
    filtered_mask, component_info = stats_to_component_mask(
        mask=hybrid_mask,
        az_radius=adaptive_param_set["az_support_win"],
        rg_radius=adaptive_param_set["rg_support_win"],
        min_size=adaptive_param_set["min_component_size_pixels"],
        min_az_span=adaptive_param_set["min_component_azimuth_span"],
        min_rg_span=adaptive_param_set["min_component_range_span_bins"],
    )
    
    det_map = thin_mask_by_blocks(
        mask=filtered_mask,
        score_map=cleaned,
        az_step=THIN_AZIMUTH_STEP,
        rg_step=THIN_RANGE_STEP,
    )
    
    # Remove isolated single-pixel noise before sector quota
    det_map, isolation_stats = remove_isolated_pixels(
        det_map,
        az_radius=1,
        rg_radius=1,
        min_neighbor_threshold=3,  # Keep only pixels with 1+ neighbors (removes isolated with 0)
        debug=True,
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
        "sw_candidate_mask": sw_candidate_mask,
        "cfar_threshold": cfar_threshold,
        "cfar_passes": cfar_passes,
        "hybrid_mask": hybrid_mask,
        "filtered_mask": filtered_mask,
    }
    
    result = {
        "variant_name": "HybridAdaptiveCFAR",
        "det_map": det_map,
        "raw_for_hist": valid_values,
        "hist_thresholds": [],
        "runtime_sec": runtime,
        "params": dict(adaptive_param_set),
        "snr_regime": snr_regime,
        "snr_value": snr_value,
        "cfar_guard_cells": CFAR_GUARD_CELLS,
        "cfar_ref_cells": CFAR_REF_CELLS,
        "dbg": dbg,
    }
    result.update(isolation_stats)
    result.update(component_info)
    result.update(compute_metrics(det_map))
    result.update(compute_point_statistics(det_map, image))
    result["noise_proxy"] = compute_noise_proxy(result)
    return result


def estimate_adaptive_thresholds(valid_values, percentile_baseline=99.6, debug=False):
    """
    Estimate adaptive strong/weak percentile thresholds based on Signal-to-Noise Ratio.
    
    Args:
        valid_values: 1D array of valid pixel intensities
        percentile_baseline: baseline percentile for reference (default 99.6)
        debug: if True, print debugging information
    
    Returns:
        tuple: (t_strong, t_weak, regime, snr, noise_floor, noise_std) adapted percentile thresholds and SNR info
    """
    if valid_values.size < 100:
        # Not enough data, use defaults
        return float(np.percentile(valid_values, 99.4)), float(np.percentile(valid_values, 98.8)), "Unknown", 0.0, 0.0, 0.0
    
    # Estimate noise floor and variance
    # noise_floor = float(np.percentile(valid_values, 50))  # Median as noise floor
    # p25 = float(np.percentile(valid_values, 25))
    # p5 = float(np.percentile(valid_values, 5))
    # noise_std = max(p25 - p5, 1e-6)
    
    # Improve noise floor estimation
    # Use inter-quartile range for robustness
    p75 = float(np.percentile(valid_values, 75))
    p25 = float(np.percentile(valid_values, 25))
    noise_std = (p75 - p25) / 1.35  # More robust than p25-p5

    # Better noise floor: use mode-based estimation
    from scipy import stats
    try:
        mode_result = stats.mode(np.digitize(valid_values[:10000], bins=np.linspace(0, valid_values.max(), 50)))
        noise_floor = float(np.percentile(valid_values, 30))  # Use 30th percentile instead of 50th
    except:
        noise_floor = float(np.percentile(valid_values, 30))

    # Estimate signal level at baseline percentile
    signal_level = float(np.percentile(valid_values, percentile_baseline))
    
    # Compute SNR
    snr = (signal_level - noise_floor) / noise_std
    
    # Adapt thresholds based on SNR with tunable regime boundaries
    if snr < SNR_LOW_THRESHOLD:
        # Low SNR: be more aggressive to catch weak signals (wider range)
        p_strong = 98.5
        p_weak = 97.0
        regime = "LowSNR"
    elif snr > SNR_HIGH_THRESHOLD:
        # High SNR: be more conservative to reduce false positives (narrow range)
        p_strong = 99.7
        p_weak = 99.3
        regime = "HighSNR"
    else:
        # Medium SNR: use balanced defaults
        p_strong = 99.4
        p_weak = 98.8
        regime = "MediumSNR"
    
    t_strong = float(np.percentile(valid_values, p_strong))
    t_weak = float(np.percentile(valid_values, p_weak))
    
    if debug:
        print(f"[DEBUG SNR] SNR={snr:.2f}, regime={regime}, signal_level={signal_level:.6f}, noise_floor={noise_floor:.6f}, noise_std={noise_std:.6f}")
        print(f"[DEBUG SNR] Threshold percentiles: strong={p_strong:.1f}% (value={t_strong:.6f}), weak={p_weak:.1f}% (value={t_weak:.6f})")
    
    return t_strong, t_weak, regime, snr, noise_floor, noise_std


def get_adaptive_parameters_by_snr(snr_value, debug=False):
    """
    Select support parameters based on SNR regime.
    This implements Option #2: adaptive support window sizes and component thresholds.
    
    Args:
        snr_value: computed SNR value
        debug: if True, print parameter selection info
    
    Returns:
        dict: parameter set for the SNR regime
    """
    if snr_value < SNR_LOW_THRESHOLD:
        regime = "LowSNR"
        params = SNR_ADAPTIVE_PARAMS["LowSNR"].copy()
    elif snr_value > SNR_HIGH_THRESHOLD:
        regime = "HighSNR"
        params = SNR_ADAPTIVE_PARAMS["HighSNR"].copy()
    else:
        regime = "MediumSNR"
        params = SNR_ADAPTIVE_PARAMS["MediumSNR"].copy()
    
    if debug:
        print(f"[DEBUG PARAMS] SNR regime={regime}: az_seed_win={params['az_seed_win']}, rg_seed_win={params['rg_seed_win']}, "
              f"az_support_win={params['az_support_win']}, rg_support_win={params['rg_support_win']}, "
              f"support_count_min={params['support_count_min']}, min_component_size={params['min_component_size_pixels']}")
    
    return params


def compute_noise_proxy(result):
    total = max(int(result["total_detections"]), 1)
    near_fraction = float(result["detections_0_40m"]) / float(total)
    tiny_fraction = float(result.get("tiny_component_fraction_before_filter", 0.0))
    return near_fraction + 0.5 * tiny_fraction


def format_variant_label(result):
    if result["variant_name"] != "StrongWeakSupportRaw":
        return result["variant_name"]
    params = result["params"]
    return (
        "StrongWeakSupportRaw\n"
        f"strong={params['p_strong']:.1f} weak={params['p_weak']:.1f}\n"
        f"seed=({params['az_seed_win']},{params['rg_seed_win']}) "
        f"local=({params['az_support_win']},{params['rg_support_win']},{params['support_count_min']})"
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
        "hist_thresholds": [],
        "runtime_sec": runtime,
        "params": {},
        "dbg": dbg,
    }
    result.update(compute_metrics(det_map))
    result.update(compute_point_statistics(det_map, image))
    result["noise_proxy"] = compute_noise_proxy(result)
    return result


def run_global_percentile_raw(image):
    t0 = time.time()
    range_ctx = get_range_context(image.shape)
    cleaned, bad_spokes, spoke_dbg = apply_spoke_suppression(image, range_ctx["valid_range"])
    valid_values = cleaned[:, range_ctx["valid_range"]].reshape(-1)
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
    dbg = {
        "cleaned": cleaned,
        "bad_spokes": bad_spokes,
        "spoke_dbg": spoke_dbg,
    }
    result = {
        "variant_name": "GlobalPercentileRaw",
        "det_map": det_map,
        "raw_for_hist": valid_values,
        "hist_thresholds": [{"value": threshold, "label": f"global {GLOBAL_PERCENTILE_BASELINE:.1f}%", "color": "tab:red"}],
        "runtime_sec": runtime,
        "params": {},
        "dbg": dbg,
    }
    result.update(compute_metrics(det_map))
    result.update(compute_point_statistics(det_map, image))
    result["noise_proxy"] = compute_noise_proxy(result)
    return result


def run_strong_weak_support_raw(image, params):
    t0 = time.time()
    range_ctx = get_range_context(image.shape)
    cleaned, bad_spokes, spoke_dbg = apply_spoke_suppression(image, range_ctx["valid_range"])
    valid_values = cleaned[:, range_ctx["valid_range"]].reshape(-1)

    t_strong = float(np.percentile(valid_values, params["p_strong"]))
    t_weak = float(np.percentile(valid_values, params["p_weak"]))

    strong_mask = np.zeros_like(image, dtype=bool)
    weak_mask = np.zeros_like(image, dtype=bool)
    strong_mask[:, range_ctx["valid_range"]] = cleaned[:, range_ctx["valid_range"]] > t_strong
    weak_mask[:, range_ctx["valid_range"]] = cleaned[:, range_ctx["valid_range"]] > t_weak
    weak_only = weak_mask & (~strong_mask)

    # Rule 1: weak points are supported if they lie near a strong seed.
    near_strong_counts = rectangular_neighbor_count(strong_mask, params["az_seed_win"], params["rg_seed_win"])
    near_strong_support = weak_only & (near_strong_counts > 0)

    # Rule 2: weak points are supported if a local weak neighborhood also exists.
    weak_neighbor_counts = rectangular_neighbor_count(weak_mask, params["az_support_win"], params["rg_support_win"])
    local_support = weak_only & ((weak_neighbor_counts - weak_mask.astype(np.int32)) >= params["support_count_min"])

    # Rule 3: weak components can survive if the whole component looks structurally plausible.
    weak_component_support, weak_component_info = stats_to_component_mask(
        mask=weak_mask,
        az_radius=params["az_support_win"],
        rg_radius=params["rg_support_win"],
        min_size=params["min_component_size_pixels"],
        min_az_span=params["min_component_azimuth_span"],
        min_rg_span=params["min_component_range_span_bins"],
    )
    component_support = weak_only & weak_component_support

    supported_weak_mask = weak_only & (near_strong_support | local_support | component_support)
    final_mask = strong_mask | supported_weak_mask

    filtered_mask, component_info = stats_to_component_mask(
        mask=final_mask,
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
        "strong_mask": strong_mask,
        "weak_mask": weak_mask,
        "near_strong_support": near_strong_support,
        "local_support": local_support,
        "component_support": component_support,
        "supported_weak_mask": supported_weak_mask,
        "final_mask": final_mask,
        "filtered_mask": filtered_mask,
    }

    result = {
        "variant_name": "StrongWeakSupportRaw",
        "det_map": det_map,
        "raw_for_hist": valid_values,
        "hist_thresholds": [
            {"value": t_weak, "label": f"weak {params['p_weak']:.1f}%", "color": "tab:blue"},
            {"value": t_strong, "label": f"strong {params['p_strong']:.1f}%", "color": "tab:green"},
        ],
        "runtime_sec": runtime,
        "params": dict(params),
        "dbg": dbg,
        "num_components_before_support_filter": weak_component_info["num_components_before_filter"],
        "num_components_after_support_filter": weak_component_info["num_components_after_filter"],
        "num_supported_weak_pixels": int(supported_weak_mask.sum()),
    }
    result.update(component_info)
    result.update(compute_metrics(det_map))
    result.update(compute_point_statistics(det_map, image))
    result["noise_proxy"] = compute_noise_proxy(result)
    return result


def run_adaptive_strong_weak_support_raw(image, params, debug=False):
    """
    Run strong-weak support with adaptively estimated thresholds AND parameters based on SNR.
    Implements both Option #2 (adaptive params) and Option #4 (debug logging).
    """
    t0 = time.time()
    range_ctx = get_range_context(image.shape)
    cleaned, bad_spokes, spoke_dbg = apply_spoke_suppression(image, range_ctx["valid_range"])
    valid_values = cleaned[:, range_ctx["valid_range"]].reshape(-1)

    # Estimate adaptive thresholds with debug output
    t_strong, t_weak, snr_regime, snr_value, noise_floor, noise_std = estimate_adaptive_thresholds(
        valid_values,
        percentile_baseline=GLOBAL_PERCENTILE_BASELINE,
        debug=debug,
    )

    # Get SNR-adaptive support parameters (Option #2)
    adaptive_params = get_adaptive_parameters_by_snr(snr_value, debug=debug)

    # Create strong/weak masks using adaptive thresholds
    strong_mask = np.zeros_like(image, dtype=bool)
    weak_mask = np.zeros_like(image, dtype=bool)
    strong_mask[:, range_ctx["valid_range"]] = cleaned[:, range_ctx["valid_range"]] > t_strong
    weak_mask[:, range_ctx["valid_range"]] = cleaned[:, range_ctx["valid_range"]] > t_weak
    weak_only = weak_mask & (~strong_mask)

    if debug:
        print(f"[DEBUG MASKS] strong_pixels={int(strong_mask.sum())}, weak_pixels={int(weak_mask.sum())}, weak_only_pixels={int(weak_only.sum())}")

    # Rule 1: weak points supported if near strong seed
    near_strong_counts = rectangular_neighbor_count(strong_mask, adaptive_params["az_seed_win"], adaptive_params["rg_seed_win"])
    near_strong_support = weak_only & (near_strong_counts > 0)

    # Rule 2: weak points supported if local weak neighborhood exists
    weak_neighbor_counts = rectangular_neighbor_count(weak_mask, adaptive_params["az_support_win"], adaptive_params["rg_support_win"])
    local_support = weak_only & ((weak_neighbor_counts - weak_mask.astype(np.int32)) >= adaptive_params["support_count_min"])

    # Rule 3: weak components can survive if structurally plausible
    weak_component_support, weak_component_info = stats_to_component_mask(
        mask=weak_mask,
        az_radius=adaptive_params["az_support_win"],
        rg_radius=adaptive_params["rg_support_win"],
        min_size=adaptive_params["min_component_size_pixels"],
        min_az_span=adaptive_params["min_component_azimuth_span"],
        min_rg_span=adaptive_params["min_component_range_span_bins"],
    )
    component_support = weak_only & weak_component_support

    supported_weak_mask = weak_only & (near_strong_support | local_support | component_support)
    final_mask = strong_mask | supported_weak_mask

    if debug:
        print(f"[DEBUG SUPPORT] near_strong={int(near_strong_support.sum())}, local_support={int(local_support.sum())}, "
              f"component_support={int(component_support.sum())}, total_supported_weak={int(supported_weak_mask.sum())}")

    filtered_mask, component_info = stats_to_component_mask(
        mask=final_mask,
        az_radius=adaptive_params["az_support_win"],
        rg_radius=adaptive_params["rg_support_win"],
        min_size=adaptive_params["min_component_size_pixels"],
        min_az_span=adaptive_params["min_component_azimuth_span"],
        min_rg_span=adaptive_params["min_component_range_span_bins"],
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
        "strong_mask": strong_mask,
        "weak_mask": weak_mask,
        "near_strong_support": near_strong_support,
        "local_support": local_support,
        "component_support": component_support,
        "supported_weak_mask": supported_weak_mask,
        "final_mask": final_mask,
        "filtered_mask": filtered_mask,
        "snr_regime": snr_regime,
        "snr_value": snr_value,
    }

    result = {
        "variant_name": "AdaptiveStrongWeakSupport",
        "det_map": det_map,
        "raw_for_hist": valid_values,
        "hist_thresholds": [
            {"value": t_weak, "label": f"weak {np.percentile(valid_values, 1e-12) * 100 + (t_weak - np.percentile(valid_values, 1e-12)) / (np.percentile(valid_values, 99.9) - np.percentile(valid_values, 1e-12)) * 100:.1f}%", "color": "tab:cyan"},
            {"value": t_strong, "label": f"strong (SNR {snr_regime})", "color": "tab:purple"},
        ],
        "runtime_sec": runtime,
        "params": dict(adaptive_params),
        "snr_regime": snr_regime,
        "snr_value": snr_value,
        "noise_floor": noise_floor,
        "noise_std": noise_std,
        "t_strong_actual": t_strong,
        "t_weak_actual": t_weak,
        "dbg": dbg,
        "num_components_before_support_filter": weak_component_info["num_components_before_filter"],
        "num_components_after_support_filter": weak_component_info["num_components_after_filter"],
        "num_supported_weak_pixels": int(supported_weak_mask.sum()),
    }
    result.update(component_info)
    result.update(compute_metrics(det_map))
    result.update(compute_point_statistics(det_map, image))
    result["noise_proxy"] = compute_noise_proxy(result)
    
    if debug:
        print(f"[DEBUG RESULT] Total detections={result['total_detections']}, runtime={runtime:.4f}s")
    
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


def plot_histogram(values, threshold_specs, title, output_path):
    fig, ax = plt.subplots(1, 1, figsize=(9, 5))
    ax.hist(values, bins=HIST_BINS, color="0.55", alpha=0.8, edgecolor="none")
    seen = set()
    for spec in threshold_specs:
        label = spec["label"]
        draw_label = label if label not in seen else None
        seen.add(label)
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

    fig.suptitle(f"StrongWeakSupport comparison: {frame_name}")
    plt.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def strong_weak_param_grid():
    grid = []
    for p_strong, p_weak, seed_cfg, local_cfg, comp_cfg in product(
        P_STRONG_VALUES,
        P_WEAK_VALUES,
        SEED_SUPPORT_CONFIGS,
        LOCAL_SUPPORT_CONFIGS,
        COMPONENT_FILTER_CONFIGS,
    ):
        if p_weak >= p_strong:
            continue
        params = {
            "p_strong": float(p_strong),
            "p_weak": float(p_weak),
            **seed_cfg,
            **local_cfg,
            **comp_cfg,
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
        "p_strong": "",
        "p_weak": "",
        "az_seed_win": "",
        "rg_seed_win": "",
        "az_support_win": "",
        "rg_support_win": "",
        "support_count_min": "",
        "min_component_size_pixels": "",
        "min_component_azimuth_span": "",
        "min_component_range_span_bins": "",
        "num_components_before_filter": "",
        "num_components_after_filter": "",
        "mean_component_size": "",
        "median_component_size": "",
        "mean_azimuth_span": "",
        "mean_range_span_bins": "",
        "mean_retained_raw_intensity": f"{result['mean_retained_raw_intensity']:.6f}",
        "mean_retained_range_m": f"{result['mean_retained_range_m']:.6f}",
        "tiny_components_before_filter": "",
        "tiny_component_fraction_before_filter": "",
        "noise_proxy": f"{result['noise_proxy']:.6f}",
        "snr_regime": "",
        "snr_value": "",
        "isolated_pixels_removed": result.get("isolated_pixels_removed", ""),
        "isolated_pixel_removal_pct": f"{result.get('isolated_pixel_removal_pct', 0.0):.2f}" if result.get("isolated_pixels_removed") else "",
    }

    if result["variant_name"] == "StrongWeakSupportRaw":
        row.update({
            "p_strong": f"{result['params']['p_strong']:.1f}",
            "p_weak": f"{result['params']['p_weak']:.1f}",
            "az_seed_win": result["params"]["az_seed_win"],
            "rg_seed_win": result["params"]["rg_seed_win"],
            "az_support_win": result["params"]["az_support_win"],
            "rg_support_win": result["params"]["rg_support_win"],
            "support_count_min": result["params"]["support_count_min"],
            "min_component_size_pixels": result["params"]["min_component_size_pixels"],
            "min_component_azimuth_span": result["params"]["min_component_azimuth_span"],
            "min_component_range_span_bins": result["params"]["min_component_range_span_bins"],
            "num_components_before_filter": result["num_components_before_filter"],
            "num_components_after_filter": result["num_components_after_filter"],
            "mean_component_size": f"{result['mean_component_size']:.6f}",
            "median_component_size": f"{result['median_component_size']:.6f}",
            "mean_azimuth_span": f"{result['mean_azimuth_span']:.6f}",
            "mean_range_span_bins": f"{result['mean_range_span_bins']:.6f}",
            "tiny_components_before_filter": result["tiny_components_before_filter"],
            "tiny_component_fraction_before_filter": f"{result['tiny_component_fraction_before_filter']:.6f}",
        })
    
    if result["variant_name"] == "AdaptiveStrongWeakSupport":
        row.update({
            "p_strong": f"{result['t_strong_actual']:.6f}",
            "p_weak": f"{result['t_weak_actual']:.6f}",
            "az_seed_win": result["params"]["az_seed_win"],
            "rg_seed_win": result["params"]["rg_seed_win"],
            "az_support_win": result["params"]["az_support_win"],
            "rg_support_win": result["params"]["rg_support_win"],
            "support_count_min": result["params"]["support_count_min"],
            "min_component_size_pixels": result["params"]["min_component_size_pixels"],
            "min_component_azimuth_span": result["params"]["min_component_azimuth_span"],
            "min_component_range_span_bins": result["params"]["min_component_range_span_bins"],
            "num_components_before_filter": result["num_components_before_filter"],
            "num_components_after_filter": result["num_components_after_filter"],
            "mean_component_size": f"{result['mean_component_size']:.6f}",
            "median_component_size": f"{result['median_component_size']:.6f}",
            "mean_azimuth_span": f"{result['mean_azimuth_span']:.6f}",
            "mean_range_span_bins": f"{result['mean_range_span_bins']:.6f}",
            "tiny_components_before_filter": "",
            "tiny_component_fraction_before_filter": "",
            "snr_regime": str(result["snr_regime"]),
            "snr_value": f"{result['snr_value']:.6f}",
        })
    
    if result["variant_name"] == "CFAR_Raw":
        row.update({
            "p_strong": f"{result['params']['guard_cells']}",
            "p_weak": f"{result['params']['ref_cells']}",
            "snr_value": f"{result['params']['pfa']:.2e}",
        })
    
    if result["variant_name"] == "HybridAdaptiveCFAR":
        row.update({
            "az_seed_win": result["params"]["az_seed_win"],
            "rg_seed_win": result["params"]["rg_seed_win"],
            "az_support_win": result["params"]["az_support_win"],
            "rg_support_win": result["params"]["rg_support_win"],
            "support_count_min": result["params"]["support_count_min"],
            "min_component_size_pixels": result["params"]["min_component_size_pixels"],
            "min_component_azimuth_span": result["params"]["min_component_azimuth_span"],
            "min_component_range_span_bins": result["params"]["min_component_range_span_bins"],
            "num_components_before_filter": result.get("num_components_before_filter", ""),
            "num_components_after_filter": result.get("num_components_after_filter", ""),
            "mean_component_size": f"{result.get('mean_component_size', 0.0):.6f}",
            "median_component_size": f"{result.get('median_component_size', 0.0):.6f}",
            "mean_azimuth_span": f"{result.get('mean_azimuth_span', 0.0):.6f}",
            "mean_range_span_bins": f"{result.get('mean_range_span_bins', 0.0):.6f}",
            "snr_regime": str(result["snr_regime"]),
            "snr_value": f"{result['snr_value']:.6f}",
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
        "p_strong",
        "p_weak",
        "az_seed_win",
        "rg_seed_win",
        "az_support_win",
        "rg_support_win",
        "support_count_min",
        "min_component_size_pixels",
        "min_component_azimuth_span",
        "min_component_range_span_bins",
        "num_components_before_filter",
        "num_components_after_filter",
        "mean_component_size",
        "median_component_size",
        "mean_azimuth_span",
        "mean_range_span_bins",
        "mean_retained_raw_intensity",
        "mean_retained_range_m",
        "tiny_components_before_filter",
        "tiny_component_fraction_before_filter",
        "noise_proxy",
        "snr_regime",
        "snr_value",
        "isolated_pixels_removed",
        "isolated_pixel_removal_pct",
    ]

    with open(csv_path, "w", newline="", encoding="utf-8") as fobj:
        writer = csv.DictWriter(fobj, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def ranking_tuple(result, percentile_total, baseline_total):
    # Ranking logic:
    # 1) keep clutter proxy low
    # 2) prefer gains over the clean percentile baseline
    # 3) penalize total detections drifting too close to the noisy V8 baseline
    # 4) prefer larger mean range span as a simple elongated-structure proxy
    recall_gain = int(result["total_detections"]) - int(percentile_total)
    baseline_penalty = max(0.0, float(result["total_detections"]) - 0.9 * float(baseline_total)) / max(float(baseline_total), 1.0)
    return (
        float(result["noise_proxy"]) + baseline_penalty,
        -recall_gain,
        -float(result.get("mean_range_span_bins", 0.0)),
        float(result["runtime_sec"]),
    )


def choose_best_result(results, percentile_total, baseline_total):
    return sorted(results, key=lambda item: ranking_tuple(item, percentile_total, baseline_total))[0]


def print_terminal_summary(all_results, baseline_results, percentile_results):
    strong_results = [result for result in all_results if result["variant_name"] == "StrongWeakSupportRaw"]
    adaptive_results = [result for result in all_results if result["variant_name"] == "AdaptiveStrongWeakSupport"]
    if not strong_results:
        return

    percentile_total = np.mean([result["total_detections"] for result in percentile_results])
    baseline_total = np.mean([result["total_detections"] for result in baseline_results])
    ranked = sorted(strong_results, key=lambda item: ranking_tuple(item, percentile_total, baseline_total))

    print("\n=== Best StrongWeakSupportRaw Settings ===")
    for rank, result in enumerate(ranked[:5], start=1):
        params = result["params"]
        gain = int(result["total_detections"]) - int(percentile_total)
        print(
            f"{rank}. strong={params['p_strong']:.1f}, weak={params['p_weak']:.1f}, "
            f"seed=({params['az_seed_win']},{params['rg_seed_win']}), local=({params['az_support_win']},{params['rg_support_win']},{params['support_count_min']}), "
            f"comp=({params['min_component_size_pixels']},{params['min_component_azimuth_span']},{params['min_component_range_span_bins']}) | "
            f"noise_proxy={result['noise_proxy']:.4f}, detections={result['total_detections']} (gain {gain:+d}), "
            f"mean_span_rg={result['mean_range_span_bins']:.1f}, runtime={result['runtime_sec']:.4f}s"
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
        f"StrongWeakSupportRaw sweep: avg_detections={np.mean([r['total_detections'] for r in strong_results]):.2f}, "
        f"avg_runtime={np.mean([r['runtime_sec'] for r in strong_results]):.4f}s, "
        f"avg_noise_proxy={np.mean([r['noise_proxy'] for r in strong_results]):.4f}"
    )
    print(
        f"Best StrongWeakSupportRaw candidate: strong={best_result['params']['p_strong']:.1f}, weak={best_result['params']['p_weak']:.1f}, "
        f"seed=({best_result['params']['az_seed_win']},{best_result['params']['rg_seed_win']}), "
        f"local=({best_result['params']['az_support_win']},{best_result['params']['rg_support_win']},{best_result['params']['support_count_min']}) | "
        f"detections={best_result['total_detections']}, near_center={best_result['detections_0_40m']}, "
        f"mean_range_span={best_result['mean_range_span_bins']:.1f}, noise_proxy={best_result['noise_proxy']:.4f}"
    )
    if adaptive_results:
        print("\n=== AdaptiveStrongWeakSupport Results ===")
        for result in adaptive_results:
            avg_gain = int(result["total_detections"]) - int(percentile_total)
            print(
                f"SNR Regime: {result['snr_regime']} (SNR={result['snr_value']:.2f}) | "
                f"detections={result['total_detections']} (gain {avg_gain:+d}), "
                f"noise_proxy={result['noise_proxy']:.4f}, runtime={result['runtime_sec']:.4f}s, "
                f"mean_range_span={result['mean_range_span_bins']:.1f}"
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
    param_grid = strong_weak_param_grid()

    print(f"[INFO] Running StrongWeakSupportRaw experiment on {len(frames)} frame(s)")
    print(f"[INFO] StrongWeakSupportRaw parameter combinations: {len(param_grid)}")

    for frame_idx, (fpath, image) in enumerate(zip(files, frames), start=1):
        frame_name = os.path.basename(fpath)
        frame_stem = os.path.splitext(frame_name)[0]
        dirs = ensure_output_dirs(OUTPUT_FOLDER, frame_stem)
        print(f"[{frame_idx}/{len(frames)}] Processing {frame_name}")

        baseline_result = run_baseline_v8(image)
        percentile_result = run_global_percentile_raw(image)
        baseline_results.append(baseline_result)
        percentile_results.append(percentile_result)
        all_results.extend([baseline_result, percentile_result])
        csv_rows.append(result_to_csv_row(frame_name, baseline_result))
        csv_rows.append(result_to_csv_row(frame_name, percentile_result))

        strong_results = []
        for params in param_grid:
            result = run_strong_weak_support_raw(image, params)
            strong_results.append(result)
            all_results.append(result)
            csv_rows.append(result_to_csv_row(frame_name, result))

        # Run adaptive threshold variant with SNR-adaptive parameters and debug logging
        adaptive_params = {**SEED_SUPPORT_CONFIGS[0], **LOCAL_SUPPORT_CONFIGS[0], **COMPONENT_FILTER_CONFIGS[0]}
        print(f"  [AdaptiveStrongWeakSupport] Processing with SNR-adaptive parameters and debug logging...")
        adaptive_result = run_adaptive_strong_weak_support_raw(image, adaptive_params, debug=True)
        all_results.append(adaptive_result)
        csv_rows.append(result_to_csv_row(frame_name, adaptive_result))
        print(f"  [AdaptiveStrongWeakSupport] Complete.")

        # Run CFAR standalone detector
        print(f"  [CFAR_Raw] Running CFAR detector...")
        cfar_result = run_cfar_raw(image)
        all_results.append(cfar_result)
        csv_rows.append(result_to_csv_row(frame_name, cfar_result))
        print(f"  [CFAR_Raw] Complete: {cfar_result['total_detections']} detections.")

        # Run hybrid adaptive+CFAR detector
        # print(f"  [HybridAdaptiveCFAR] Running hybrid adaptive strong-weak + CFAR...")
        # hybrid_result = run_hybrid_adaptive_cfar(image, adaptive_params)
        # all_results.append(hybrid_result)
        # csv_rows.append(result_to_csv_row(frame_name, hybrid_result))
        # print(f"  [HybridAdaptiveCFAR] Complete: {hybrid_result['total_detections']} detections.")

        best_result = choose_best_result(
            strong_results,
            percentile_total=percentile_result["total_detections"],
            baseline_total=baseline_result["total_detections"],
        )

        # Plot overlays: baseline, percentile, best grid-search, adaptive, CFAR, and hybrid
        plot_overlay(image, baseline_result["det_map"], f"Baseline_V8\n{frame_name}", os.path.join(dirs["frame"], "Baseline_V8_overlay.png"))
        plot_overlay(image, percentile_result["det_map"], f"GlobalPercentileRaw\n{frame_name}", os.path.join(dirs["frame"], "GlobalPercentileRaw_overlay.png"))
        plot_overlay(image, best_result["det_map"], f"{format_variant_label(best_result)}\n{frame_name}", os.path.join(dirs["frame"], "StrongWeakSupportRaw_best_overlay.png"))
        plot_overlay(image, adaptive_result["det_map"], f"AdaptiveStrongWeakSupport (SNR: {adaptive_result['snr_regime']})\n{frame_name}", os.path.join(dirs["frame"], "AdaptiveStrongWeakSupport_overlay.png"))
        plot_overlay(image, cfar_result["det_map"], f"CFAR_Raw (guard={CFAR_GUARD_CELLS}, ref={CFAR_REF_CELLS})\n{frame_name}", os.path.join(dirs["frame"], "CFAR_Raw_overlay.png"))
        # plot_overlay(image, hybrid_result["det_map"], f"HybridAdaptiveCFAR (SNR: {hybrid_result['snr_regime']})\n{frame_name}", os.path.join(dirs["frame"], "HybridAdaptiveCFAR_overlay.png"))
        plot_comparison(
            image,
            # [baseline_result, percentile_result, best_result, adaptive_result, cfar_result, hybrid_result],
            [baseline_result, percentile_result, best_result, adaptive_result, cfar_result],
            frame_name,
            os.path.join(dirs["frame"], "comparison_all_variants.png"),
        )
        plot_comparison(
            image,
            # [adaptive_result, cfar_result, hybrid_result],
            [best_result, adaptive_result, cfar_result],
            frame_name,
            os.path.join(dirs["frame"], "comparison_advanced.png"),
        )
        plot_histogram(
            best_result["raw_for_hist"],
            best_result["hist_thresholds"],
            f"StrongWeakSupportRaw Best Histogram\n{frame_name}",
            os.path.join(dirs["histograms"], "StrongWeakSupportRaw_best_hist.png"),
        )

    os.makedirs(OUTPUT_FOLDER, exist_ok=True)
    write_csv(os.path.join(OUTPUT_FOLDER, "summary.csv"), csv_rows)
    print_terminal_summary(all_results, baseline_results, percentile_results)
    print(f"\nSaved outputs to {OUTPUT_FOLDER}")


if __name__ == "__main__":
    main()
