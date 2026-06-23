import os
import glob
import time
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image


# ============================================================
# IO
# ============================================================

def load_png_frames(folder, pattern="*.png", max_frames=None):
    print(f"[INFO] Looking for PNG files in: {folder}")
    files = sorted(glob.glob(os.path.join(folder, pattern)))
    print(f"[INFO] Found {len(files)} files")

    if max_frames is not None:
        files = files[:max_frames]
        print(f"[INFO] Using first {len(files)} files")

    frames = []
    for i, f in enumerate(files):
        print(f"[LOAD] ({i+1}/{len(files)}) {f}")
        img = Image.open(f).convert("L")
        arr = np.asarray(img, dtype=np.float32)
        if arr.max() > 0:
            arr = arr / 255.0
        print(f"[LOAD] shape={arr.shape}, min={arr.min():.4f}, max={arr.max():.4f}")
        frames.append(arr)

    print("[INFO] Finished loading frames")
    return files, frames


# ============================================================
# Helpers
# ============================================================

def moving_average_1d(x, win):
    if win <= 1:
        return x.astype(np.float32).copy()
    if win % 2 == 0:
        win += 1
    pad = win // 2
    x_pad = np.pad(x, (pad, pad), mode="edge")
    kernel = np.ones(win, dtype=np.float32) / float(win)
    y = np.convolve(x_pad, kernel, mode="valid")
    return y.astype(np.float32)


def moving_average_axis1(image, win):
    out = np.zeros_like(image, dtype=np.float32)
    for a in range(image.shape[0]):
        out[a] = moving_average_1d(image[a], win)
    return out


def moving_average_axis0_wrap(image, win):
    if win <= 1:
        return image.astype(np.float32).copy()
    if win % 2 == 0:
        win += 1

    A, R = image.shape
    pad = win // 2
    img_pad = np.vstack([image[-pad:, :], image, image[:pad, :]])

    out = np.zeros_like(image, dtype=np.float32)
    kernel = np.ones(win, dtype=np.float32) / float(win)

    for r in range(R):
        out[:, r] = np.convolve(img_pad[:, r], kernel, mode="valid")
    return out


def robust_zscore(x, eps=1e-6):
    med = np.median(x)
    mad = np.median(np.abs(x - med)) + eps
    return 0.6745 * (x - med) / mad


def longest_true_run(mask_1d):
    best = 0
    cur = 0
    for v in mask_1d:
        if v:
            cur += 1
            if cur > best:
                best = cur
        else:
            cur = 0
    return best


def range_masks_from_meters(r_m, min_range_m, near_ring_m, mid_range_m, far_range_m, max_range_m):
    valid = (r_m >= min_range_m)
    if max_range_m is not None:
        valid &= (r_m <= max_range_m)

    band_near = valid & (r_m < near_ring_m)
    band_mid = valid & (r_m >= near_ring_m) & (r_m < mid_range_m)
    band_far = valid & (r_m >= mid_range_m) & (r_m < far_range_m)
    band_very_far = valid & (r_m >= far_range_m)

    return valid, band_near, band_mid, band_far, band_very_far


def circular_azimuth_index(a, A):
    return a % A


# ============================================================
# Soft local support score
# ============================================================

def compute_soft_support(candidate_map, az_win=2, rg_drift=6):
    """
    Compute a soft support score for each candidate point.
    Unlike V7, this does NOT reject points.
    It only measures how many nearby azimuth rows contain a candidate
    at a similar range.
    """
    A, R = candidate_map.shape
    support = np.zeros((A, R), dtype=np.float32)

    candidate_indices = np.argwhere(candidate_map > 0)

    for a, r in candidate_indices:
        score = 0.0
        for da in range(-az_win, az_win + 1):
            if da == 0:
                continue
            aa = circular_azimuth_index(a + da, A)
            r0 = max(0, r - rg_drift)
            r1 = min(R, r + rg_drift + 1)

            if np.any(candidate_map[aa, r0:r1] > 0):
                score += 1.0

        support[a, r] = score

    return support


# ============================================================
# Band-wise sector quota
# ============================================================

def apply_sector_quota_for_band(
    det_map,
    band_mask,
    residual2,
    cleaned,
    support_map,
    num_sectors,
    max_points_per_sector,
    w_residual=1.0,
    w_raw=1.0,
    w_support=0.35,
):
    updated = det_map.copy()
    A, R = det_map.shape
    sector_size = int(np.ceil(A / num_sectors))

    if max_points_per_sector is None:
        return updated

    for s in range(num_sectors):
        a0 = s * sector_size
        a1 = min(A, (s + 1) * sector_size)
        if a0 >= A:
            continue

        block = updated[a0:a1].copy()
        block[:, ~band_mask] = 0

        az_idx, rg_idx = np.where(block > 0)
        if len(az_idx) <= max_points_per_sector:
            continue

        az_global = az_idx + a0

        scores = (
            w_residual * residual2[az_global, rg_idx] +
            w_raw * cleaned[az_global, rg_idx] +
            w_support * support_map[az_global, rg_idx]
        )

        order = np.argsort(scores)[::-1]
        keep_idx = order[:max_points_per_sector]

        keep_block = np.zeros_like(block, dtype=np.uint8)
        keep_block[az_idx[keep_idx], rg_idx[keep_idx]] = 1

        updated[a0:a1, band_mask] = 0
        updated[a0:a1] |= keep_block

    return updated


# ============================================================
# Core filter V8
# ============================================================

def fast_maritime_filter_v8(
    image,
    range_bin_length=0.155,

    # range gates
    min_range_m=15.0,
    near_ring_m=40.0,
    mid_range_m=160.0,
    far_range_m=350.0,
    max_range_m=None,

    # background
    local_bg_win=81,
    range_bg_win=41,
    azimuth_bg_win=9,

    # spoke rejection
    spoke_energy_z_thr=2.5,
    spoke_occ_thr=0.15,
    spoke_run_thr_ratio=0.15,
    spoke_attenuation=0.15,
    coarse_high_q=0.97,

    # thresholds
    residual_q_near=0.998,
    residual_q_mid=0.996,
    residual_q_far=0.9965,
    residual_q_very_far=0.997,

    raw_q_near=0.995,
    raw_q_mid=0.985,
    raw_q_far=0.980,
    raw_q_very_far=0.980,

    # thinning
    min_peak_separation=6,

    # soft support
    support_az_win=2,
    support_rg_drift=6,

    # quotas
    num_sectors=20,
    max_points_per_sector_near=8,
    max_points_per_sector_mid=14,
    max_points_per_sector_far=18,
    max_points_per_sector_very_far=18,

    # ranking weights
    w_residual=1.0,
    w_raw=1.0,
    w_support=0.35,

    debug=True,
):
    t0 = time.time()
    image = image.astype(np.float32)
    A, R = image.shape

    if debug:
        print("[FAST-V8] Starting fast maritime filter V8")
        print(f"[FAST-V8] image shape = {image.shape}")
        print(f"[FAST-V8] min_range_m={min_range_m}, near_ring_m={near_ring_m}, mid_range_m={mid_range_m}, far_range_m={far_range_m}, max_range_m={max_range_m}")
        print(f"[FAST-V8] support soft score: az_win={support_az_win}, rg_drift={support_rg_drift}")
        print(f"[FAST-V8] weights: residual={w_residual}, raw={w_raw}, support={w_support}")

    # --------------------------------------------------------
    # Step 0: range masks
    # --------------------------------------------------------
    r_idx = np.arange(R, dtype=np.float32)
    r_m = r_idx * range_bin_length

    valid_range, band_near, band_mid, band_far, band_very_far = range_masks_from_meters(
        r_m=r_m,
        min_range_m=min_range_m,
        near_ring_m=near_ring_m,
        mid_range_m=mid_range_m,
        far_range_m=far_range_m,
        max_range_m=max_range_m,
    )

    # --------------------------------------------------------
    # Step 1: spoke anomaly detection
    # --------------------------------------------------------
    coarse_thr = np.quantile(image[:, valid_range], coarse_high_q)

    spoke_energy = image[:, valid_range].sum(axis=1)
    spoke_occ = (image[:, valid_range] > coarse_thr).mean(axis=1)

    spoke_run = np.zeros(A, dtype=np.float32)
    for a in range(A):
        spoke_run[a] = longest_true_run(image[a, valid_range] > coarse_thr)

    spoke_energy_z = robust_zscore(spoke_energy)
    spoke_run_ratio = spoke_run / max(1, int(valid_range.sum()))

    bad_spokes = (
        (spoke_energy_z > spoke_energy_z_thr) |
        (spoke_occ > spoke_occ_thr) |
        (spoke_run_ratio > spoke_run_thr_ratio)
    )

    cleaned = image.copy()
    cleaned[bad_spokes, :] *= spoke_attenuation

    # --------------------------------------------------------
    # Step 2: range background subtraction
    # --------------------------------------------------------
    local_bg = moving_average_axis1(cleaned, local_bg_win)
    residual_r = cleaned - local_bg

    # --------------------------------------------------------
    # Step 3: weak global range correction
    # --------------------------------------------------------
    range_baseline = np.median(residual_r, axis=0).astype(np.float32)
    range_baseline_smooth = moving_average_1d(range_baseline, range_bg_win)
    residual_rg = residual_r - 0.5 * range_baseline_smooth[None, :]

    # --------------------------------------------------------
    # Step 4: azimuth de-streaking
    # --------------------------------------------------------
    az_bg = moving_average_axis0_wrap(residual_rg, azimuth_bg_win)
    residual2 = residual_rg - 0.7 * az_bg
    residual2[:, ~valid_range] = -np.inf

    # --------------------------------------------------------
    # Step 5: 2D local maxima
    # --------------------------------------------------------
    center = residual2[1:-1, 1:-1]
    up = residual2[:-2, 1:-1]
    down = residual2[2:, 1:-1]
    left = residual2[1:-1, :-2]
    right = residual2[1:-1, 2:]

    is_local_max_2d = (
        (center > up) &
        (center >= down) &
        (center > left) &
        (center >= right)
    )

    core_map = np.zeros((A, R), dtype=bool)
    core_map[1:-1, 1:-1] = is_local_max_2d

    def apply_band(band_mask, q_res, q_raw):
        if not np.any(band_mask):
            return None, None, np.zeros((A, R), dtype=np.uint8)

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
        return thr_res, thr_raw, band_det

    thr_res_near, thr_raw_near, det_near = apply_band(band_near, residual_q_near, raw_q_near)
    thr_res_mid, thr_raw_mid, det_mid = apply_band(band_mid, residual_q_mid, raw_q_mid)
    thr_res_far, thr_raw_far, det_far = apply_band(band_far, residual_q_far, raw_q_far)
    thr_res_vfar, thr_raw_vfar, det_vfar = apply_band(band_very_far, residual_q_very_far, raw_q_very_far)

    det_map = ((det_near + det_mid + det_far + det_vfar) > 0).astype(np.uint8)
    det_map[:, ~valid_range] = 0

    # --------------------------------------------------------
    # Step 6: per-azimuth separation
    # --------------------------------------------------------
    if min_peak_separation > 1:
        for a in range(A):
            bins = np.where(det_map[a] > 0)[0]
            if len(bins) <= 1:
                continue

            keep = []
            last_kept = -10**9
            for b in bins:
                if b - last_kept >= min_peak_separation:
                    keep.append(b)
                    last_kept = b
                else:
                    prev_b = keep[-1]
                    if residual2[a, b] > residual2[a, prev_b]:
                        keep[-1] = b
                        last_kept = b

            new_row = np.zeros(R, dtype=np.uint8)
            new_row[np.array(keep, dtype=int)] = 1
            det_map[a] = new_row

    det_before_quota = int(det_map.sum())

    # --------------------------------------------------------
    # Step 7: soft support score
    # --------------------------------------------------------
    support_map = compute_soft_support(
        candidate_map=det_map,
        az_win=support_az_win,
        rg_drift=support_rg_drift,
    )

    # --------------------------------------------------------
    # Step 8: band-wise sector quotas
    # --------------------------------------------------------
    det_map = apply_sector_quota_for_band(
        det_map, band_near, residual2, cleaned, support_map,
        num_sectors, max_points_per_sector_near,
        w_residual=w_residual, w_raw=w_raw, w_support=w_support
    )
    det_map = apply_sector_quota_for_band(
        det_map, band_mid, residual2, cleaned, support_map,
        num_sectors, max_points_per_sector_mid,
        w_residual=w_residual, w_raw=w_raw, w_support=w_support
    )
    det_map = apply_sector_quota_for_band(
        det_map, band_far, residual2, cleaned, support_map,
        num_sectors, max_points_per_sector_far,
        w_residual=w_residual, w_raw=w_raw, w_support=w_support
    )
    det_map = apply_sector_quota_for_band(
        det_map, band_very_far, residual2, cleaned, support_map,
        num_sectors, max_points_per_sector_very_far,
        w_residual=w_residual, w_raw=w_raw, w_support=w_support
    )

    det_after_quota = int(det_map.sum())
    elapsed = time.time() - t0

    if debug:
        print(f"[FAST-V8] Done in {elapsed:.4f} s")
        print(f"[FAST-V8] bad spokes = {int(bad_spokes.sum())} / {A}")
        print(f"[FAST-V8] detections before quota = {det_before_quota}")
        print(f"[FAST-V8] detections after quota  = {det_after_quota}")
        if thr_res_near is not None:
            print(f"[FAST-V8] near     residual thr = {thr_res_near:.4f}, raw thr = {thr_raw_near:.4f}")
        if thr_res_mid is not None:
            print(f"[FAST-V8] mid      residual thr = {thr_res_mid:.4f}, raw thr = {thr_raw_mid:.4f}")
        if thr_res_far is not None:
            print(f"[FAST-V8] far      residual thr = {thr_res_far:.4f}, raw thr = {thr_raw_far:.4f}")
        if thr_res_vfar is not None:
            print(f"[FAST-V8] very_far residual thr = {thr_res_vfar:.4f}, raw thr = {thr_raw_vfar:.4f}")

    dbg = {
        "cleaned": cleaned,
        "local_bg": local_bg,
        "residual_r": residual_r,
        "range_baseline": range_baseline,
        "range_baseline_smooth": range_baseline_smooth,
        "az_bg": az_bg,
        "residual2": residual2,
        "bad_spokes": bad_spokes,
        "spoke_energy": spoke_energy,
        "spoke_energy_z": spoke_energy_z,
        "spoke_occ": spoke_occ,
        "spoke_run": spoke_run,
        "support_map": support_map,
        "elapsed_s": elapsed,
    }

    return det_map, dbg


# ============================================================
# Analysis
# ============================================================

def print_detection_analysis(det_map, range_bin_length):
    A, R = det_map.shape
    total = int(det_map.sum())

    print("\n[ANALYSIS] Detection summary")
    print(f"[ANALYSIS] total detections = {total}")

    det_per_az = det_map.sum(axis=1)
    print(
        f"[ANALYSIS] detections/azimuth: "
        f"min={det_per_az.min()}, max={det_per_az.max()}, mean={det_per_az.mean():.2f}"
    )

    def count_in_range(r0, r1):
        b0 = int(r0 / range_bin_length)
        b1 = min(R, int(r1 / range_bin_length))
        return int(det_map[:, b0:b1].sum())

    print(f"[ANALYSIS] detections in 0-40m     = {count_in_range(0, 40)}")
    print(f"[ANALYSIS] detections in 40-160m   = {count_in_range(40, 160)}")
    print(f"[ANALYSIS] detections in 160-350m  = {count_in_range(160, 350)}")
    print(f"[ANALYSIS] detections in >350m     = {int(det_map[:, int(350 / range_bin_length):].sum())}")


# ============================================================
# Debug
# ============================================================

def debug_one_azimuth(image, det_map, dbg, azimuth_index):
    row_raw = image[azimuth_index]
    row_clean = dbg["cleaned"][azimuth_index]
    row_bg = dbg["local_bg"][azimuth_index]
    row_res = dbg["residual2"][azimuth_index]
    row_support = dbg["support_map"][azimuth_index]
    detected_bins = np.where(det_map[azimuth_index] > 0)[0]

    print("\n[DEBUG-AZ] One azimuth inspection")
    print(f"[DEBUG-AZ] azimuth index = {azimuth_index}")
    print(f"[DEBUG-AZ] bad spoke ? {bool(dbg['bad_spokes'][azimuth_index])}")
    print(f"[DEBUG-AZ] detections on this azimuth = {len(detected_bins)}")

    fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True)

    axes[0].plot(row_raw, label="raw intensity", linewidth=1.0)
    axes[0].plot(row_clean, label="cleaned intensity", linewidth=1.0)
    axes[0].plot(row_bg, label="range background", linewidth=1.0)
    axes[0].legend()
    axes[0].grid(True, linestyle="--", alpha=0.3)
    axes[0].set_title(f"Azimuth {azimuth_index}: raw / cleaned / background")

    axes[1].plot(row_res, label="final residual", linewidth=1.0)
    if len(detected_bins) > 0:
        axes[1].scatter(detected_bins, row_res[detected_bins], s=16, label="detections")
    axes[1].legend()
    axes[1].grid(True, linestyle="--", alpha=0.3)
    axes[1].set_title(f"Azimuth {azimuth_index}: residual + detections")

    axes[2].plot(row_support, label="soft support score", linewidth=1.0)
    if len(detected_bins) > 0:
        axes[2].scatter(detected_bins, row_support[detected_bins], s=16, label="kept")
    axes[2].legend()
    axes[2].grid(True, linestyle="--", alpha=0.3)
    axes[2].set_title(f"Azimuth {azimuth_index}: soft support")
    axes[2].set_xlabel("range bin")

    plt.tight_layout()
    plt.show()


# ============================================================
# Visualisation
# ============================================================

def polar_image_to_cartesian_background(
    image,
    range_bin_length=0.155,
    cart_resolution=1.0,
    max_range_m=None,
    azimuth_offset_deg=0.0,
):
    A, R = image.shape

    if max_range_m is None:
        max_range_m = R * range_bin_length

    xs = np.arange(-max_range_m, max_range_m + cart_resolution, cart_resolution)
    ys = np.arange(-max_range_m, max_range_m + cart_resolution, cart_resolution)
    xx, yy = np.meshgrid(xs, ys)

    rho = np.sqrt(xx**2 + yy**2)
    theta = np.arctan2(yy, xx) - np.deg2rad(azimuth_offset_deg)
    theta = np.mod(theta, 2.0 * np.pi)

    az = theta / (2.0 * np.pi) * A
    rg = rho / range_bin_length

    az_idx = np.round(az).astype(int) % A
    rg_idx = np.round(rg).astype(int)

    cart_img = np.zeros_like(xx, dtype=np.float32)
    valid = (rg_idx >= 0) & (rg_idx < R)
    cart_img[valid] = image[az_idx[valid], rg_idx[valid]]

    extent = [xs.min(), xs.max(), ys.min(), ys.max()]
    return cart_img, extent


def visualize_cartesian(
    image,
    det_map,
    dbg,
    title,
    range_bin_length=0.155,
    azimuth_offset_deg=0.0,
    show_background=True,
    cart_resolution=2.0,
    max_range_m=None,
    point_size=4,
    color_mode="raw",
):
    fig, ax = plt.subplots(1, 1, figsize=(9, 9))

    if show_background:
        cart_img, extent = polar_image_to_cartesian_background(
            image=image,
            range_bin_length=range_bin_length,
            cart_resolution=cart_resolution,
            max_range_m=max_range_m,
            azimuth_offset_deg=azimuth_offset_deg,
        )
        ax.imshow(cart_img, extent=extent, origin="lower", cmap="gray", aspect="equal")

    az_idx, rg_idx = np.where(det_map > 0)
    if len(az_idx) > 0:
        theta = az_idx / det_map.shape[0] * 2.0 * np.pi + np.deg2rad(azimuth_offset_deg)
        rho = rg_idx.astype(np.float32) * range_bin_length
        x = rho * np.cos(theta)
        y = rho * np.sin(theta)

        if color_mode == "residual":
            c = dbg["residual2"][az_idx, rg_idx]
            cmap = "turbo"
            label = "residual"
        elif color_mode == "support":
            c = dbg["support_map"][az_idx, rg_idx]
            cmap = "viridis"
            label = "soft support"
        elif color_mode == "range":
            c = rho
            cmap = "viridis"
            label = "range [m]"
        else:
            c = image[az_idx, rg_idx]
            cmap = "autumn"
            label = "raw intensity"

        sc = ax.scatter(x, y, c=c, s=point_size, cmap=cmap)
        cbar = plt.colorbar(sc, ax=ax)
        cbar.set_label(label)

    ax.set_title(title)
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_aspect("equal")
    ax.grid(True, linestyle="--", alpha=0.3)
    plt.tight_layout()
    plt.show()


# ============================================================
# Main
# ============================================================

def main():
    print("[MAIN] Starting fast maritime filter V8 script")

    folder = "./radar_png"
    pattern = "*.png"
    max_frames = 1

    TRANSPOSE_IMAGE = False
    RANGE_BIN_LENGTH = 0.155
    AZIMUTH_OFFSET_DEG = 0.0
    VIS_MAX_RANGE_M = None

    files, frames = load_png_frames(folder, pattern=pattern, max_frames=max_frames)
    if len(frames) == 0:
        raise RuntimeError(f"No PNG files found in {folder}")

    proc_frames = []
    for img in frames:
        if TRANSPOSE_IMAGE:
            img = img.T
        proc_frames.append(img)

    for i, image in enumerate(proc_frames):
        frame_name = os.path.basename(files[i])
        print("=" * 70)
        print(f"[MAIN] Processing frame {i+1}/{len(proc_frames)}: {frame_name}")

        det_map, dbg = fast_maritime_filter_v8(
            image=image,
            range_bin_length=RANGE_BIN_LENGTH,

            min_range_m=15.0,
            near_ring_m=40.0,
            mid_range_m=160.0,
            far_range_m=350.0,
            max_range_m=None,

            local_bg_win=81,
            range_bg_win=41,
            azimuth_bg_win=9,

            spoke_energy_z_thr=2.5,
            spoke_occ_thr=0.15,
            spoke_run_thr_ratio=0.15,
            spoke_attenuation=0.15,
            coarse_high_q=0.97,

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

            debug=True,
        )

        print_detection_analysis(det_map, RANGE_BIN_LENGTH)

        az_idx = int(np.argmax(det_map.sum(axis=1)))
        debug_one_azimuth(image, det_map, dbg, az_idx)

        visualize_cartesian(
            image=image,
            det_map=det_map,
            dbg=dbg,
            title=f"Fast Maritime Filter V8\n{frame_name}",
            range_bin_length=RANGE_BIN_LENGTH,
            azimuth_offset_deg=AZIMUTH_OFFSET_DEG,
            show_background=True,
            cart_resolution=2.0,
            max_range_m=VIS_MAX_RANGE_M,
            point_size=5,
            color_mode="raw",   # changed from range to raw intensity
        )


if __name__ == "__main__":
    main()