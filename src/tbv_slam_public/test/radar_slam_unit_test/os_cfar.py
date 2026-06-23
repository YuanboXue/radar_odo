import os
import glob
import time
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image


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


def os_cfar_1d_standard(
    image,
    guard_r=4,
    ref_r=30,
    rank_ratio=0.25,
    alpha=6.0,
    min_ref_cells=8,
    debug=True,
):
    """
    Standard 1D OS-CFAR along range, independently on each azimuth.

    image: [azimuth, range], normalized float
    returns:
        det_map: binary detection map
        thr_map: threshold map
    """
    t0 = time.time()

    num_a, num_r = image.shape
    det_map = np.zeros((num_a, num_r), dtype=np.uint8)
    thr_map = np.zeros((num_a, num_r), dtype=np.float32)

    start_r = ref_r + guard_r
    end_r = num_r - (ref_r + guard_r)

    if debug:
        print("[OS1D] Starting standard 1D OS-CFAR")
        print(f"[OS1D] image shape = {image.shape}")
        print(f"[OS1D] guard_r={guard_r}, ref_r={ref_r}")
        print(f"[OS1D] rank_ratio={rank_ratio}, alpha={alpha}")
        print(f"[OS1D] valid CUT range bins = [{start_r}, {end_r})")
        print(f"[OS1D] approx CUTs = {num_a * max(0, end_r - start_r)}")

    for a0 in range(num_a):
        if debug and (a0 % 20 == 0 or a0 == num_a - 1):
            elapsed = time.time() - t0
            print(f"[OS1D] azimuth row {a0+1}/{num_a}  elapsed={elapsed:.2f}s")

        row = image[a0]

        for r0 in range(start_r, end_r):
            left_refs = row[r0 - guard_r - ref_r : r0 - guard_r]
            right_refs = row[r0 + guard_r + 1 : r0 + guard_r + 1 + ref_r]
            refs = np.concatenate([left_refs, right_refs], axis=0)

            if refs.shape[0] < min_ref_cells:
                continue

            refs_sorted = np.sort(refs)
            k = int(rank_ratio * (len(refs_sorted) - 1))
            z_k = refs_sorted[k]
            threshold = 0.45
            thr_map[a0, r0] = threshold

            if row[r0] > threshold:
                det_map[a0, r0] = 1

    elapsed = time.time() - t0
    if debug:
        print(f"[OS1D] Finished in {elapsed:.2f}s")
        print(f"[OS1D] detections = {int(det_map.sum())}")

    return det_map, thr_map


def polar_detections_to_cartesian(
    det_map,
    image=None,
    range_bin_length=0.155,
    azimuth_offset_deg=0.0,
    use_pixel_intensity_as_color=False,
    max_points=None,
):
    az_idx, r_idx = np.where(det_map > 0)

    if len(az_idx) == 0:
        return np.array([]), np.array([]), np.array([])

    num_azimuths = det_map.shape[0]
    theta = (az_idx / num_azimuths) * 2.0 * np.pi + np.deg2rad(azimuth_offset_deg)
    rho = r_idx.astype(np.float32) * range_bin_length

    x = rho * np.cos(theta)
    y = rho * np.sin(theta)

    if image is not None and use_pixel_intensity_as_color:
        c = image[az_idx, r_idx]
    else:
        c = np.ones_like(x, dtype=np.float32)

    if max_points is not None and len(x) > max_points:
        idx = np.random.choice(len(x), max_points, replace=False)
        x = x[idx]
        y = y[idx]
        c = c[idx]

    return x, y, c


def polar_image_to_cartesian_background(
    image,
    range_bin_length=0.155,
    cart_resolution=1.0,
    max_range_m=None,
    azimuth_offset_deg=0.0,
):
    num_a, num_r = image.shape
    if max_range_m is None:
        max_range_m = (num_r - 1) * range_bin_length

    xs = np.arange(-max_range_m, max_range_m + cart_resolution, cart_resolution)
    ys = np.arange(-max_range_m, max_range_m + cart_resolution, cart_resolution)

    xx, yy = np.meshgrid(xs, ys)
    rho = np.sqrt(xx**2 + yy**2)
    theta = np.arctan2(yy, xx) - np.deg2rad(azimuth_offset_deg)
    theta = np.mod(theta, 2.0 * np.pi)

    az = theta / (2.0 * np.pi) * num_a
    rg = rho / range_bin_length

    az_idx = np.round(az).astype(int) % num_a
    rg_idx = np.round(rg).astype(int)

    cart_img = np.zeros_like(xx, dtype=np.float32)
    valid = (rg_idx >= 0) & (rg_idx < num_r)
    cart_img[valid] = image[az_idx[valid], rg_idx[valid]]

    extent = [xs.min(), xs.max(), ys.min(), ys.max()]
    return cart_img, extent


def visualize_cartesian(
    image,
    det_map,
    title,
    range_bin_length=0.155,
    azimuth_offset_deg=0.0,
    show_background=True,
    cart_resolution=1.0,
    max_range_m=None,
    point_size=3,
):
    fig, ax = plt.subplots(1, 1, figsize=(8, 8))

    if show_background:
        cart_img, extent = polar_image_to_cartesian_background(
            image=image,
            range_bin_length=range_bin_length,
            cart_resolution=cart_resolution,
            max_range_m=max_range_m,
            azimuth_offset_deg=azimuth_offset_deg,
        )
        ax.imshow(
            cart_img,
            extent=extent,
            origin="lower",
            cmap="gray",
            aspect="equal",
        )

    x, y, c = polar_detections_to_cartesian(
        det_map=det_map,
        image=image,
        range_bin_length=range_bin_length,
        azimuth_offset_deg=azimuth_offset_deg,
        use_pixel_intensity_as_color=True,
        max_points=50000,
    )

    if len(x) > 0:
        ax.scatter(x, y, c=c, s=point_size, cmap="autumn")

    ax.set_title(title)
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_aspect("equal")
    ax.grid(True, linestyle="--", alpha=0.3)
    plt.tight_layout()
    plt.show()


def print_detection_analysis(det_map, range_bin_length):
    num_a, num_r = det_map.shape
    total = int(det_map.sum())
    print("\n[ANALYSIS] Detection summary")
    print(f"[ANALYSIS] total detections = {total}")

    det_per_az = det_map.sum(axis=1)
    print(f"[ANALYSIS] detections/azimuth: min={det_per_az.min()}, max={det_per_az.max()}, mean={det_per_az.mean():.2f}")

    near_m = 30.0
    mid_m = 150.0
    far_m = 400.0

    near_bin = min(num_r, int(near_m / range_bin_length))
    mid_bin = min(num_r, int(mid_m / range_bin_length))
    far_bin = min(num_r, int(far_m / range_bin_length))

    near_count = int(det_map[:, :near_bin].sum())
    mid_count = int(det_map[:, near_bin:mid_bin].sum())
    far_count = int(det_map[:, mid_bin:far_bin].sum())
    very_far_count = int(det_map[:, far_bin:].sum())

    print(f"[ANALYSIS] detections in 0-{near_m:.0f}m     = {near_count}")
    print(f"[ANALYSIS] detections in {near_m:.0f}-{mid_m:.0f}m = {mid_count}")
    print(f"[ANALYSIS] detections in {mid_m:.0f}-{far_m:.0f}m = {far_count}")
    print(f"[ANALYSIS] detections in >{far_m:.0f}m      = {very_far_count}")

    max_az = int(np.argmax(det_per_az))
    min_az = int(np.argmin(det_per_az))
    print(f"[ANALYSIS] azimuth with most detections = {max_az} ({det_per_az[max_az]})")
    print(f"[ANALYSIS] azimuth with fewest detections = {min_az} ({det_per_az[min_az]})")


def debug_one_azimuth(
    image,
    det_map,
    thr_map,
    azimuth_index,
    guard_r,
    ref_r,
    rank_ratio,
    alpha,
):
    row = image[azimuth_index]
    det_row = det_map[azimuth_index]
    thr_row = thr_map[azimuth_index]

    detected_bins = np.where(det_row > 0)[0]

    print("\n[DEBUG-AZ] One azimuth inspection")
    print(f"[DEBUG-AZ] azimuth index = {azimuth_index}")
    print(f"[DEBUG-AZ] number of detections on this azimuth = {len(detected_bins)}")

    if len(detected_bins) == 0:
        print("[DEBUG-AZ] No detections on this azimuth, nothing more to inspect.")
        return

    # choose first detected CUT for inspection
    r0 = int(detected_bins[len(detected_bins) // 2])

    left_refs = row[r0 - guard_r - ref_r : r0 - guard_r]
    right_refs = row[r0 + guard_r + 1 : r0 + guard_r + 1 + ref_r]
    refs = np.concatenate([left_refs, right_refs], axis=0)
    refs_sorted = np.sort(refs)
    k = int(rank_ratio * (len(refs_sorted) - 1))
    z_k = refs_sorted[k]
    threshold = alpha * z_k
    cut_val = row[r0]

    print(f"[DEBUG-AZ] inspected CUT range bin = {r0}")
    print(f"[DEBUG-AZ] CUT value = {cut_val:.4f}")
    print(f"[DEBUG-AZ] ordered-stat index k = {k} / {len(refs_sorted)-1}")
    print(f"[DEBUG-AZ] chosen z_k = {z_k:.4f}")
    print(f"[DEBUG-AZ] threshold = {threshold:.4f}")
    print(f"[DEBUG-AZ] CUT > threshold ? {cut_val > threshold}")

    fig, ax = plt.subplots(1, 1, figsize=(14, 5))
    ax.plot(row, label="azimuth intensity", linewidth=1.0)
    ax.plot(thr_row, label="OS-CFAR threshold", linewidth=1.0)

    ax.axvspan(r0 - guard_r - ref_r, r0 - guard_r - 1, alpha=0.2, label="left refs")
    ax.axvspan(r0 + guard_r + 1, r0 + guard_r + ref_r, alpha=0.2, label="right refs")
    ax.axvspan(r0 - guard_r, r0 + guard_r, alpha=0.25, label="guard")
    ax.axvline(r0, linestyle="--", label="CUT")

    ax.set_title(f"OS-CFAR debug on azimuth {azimuth_index}, CUT bin {r0}")
    ax.set_xlabel("range bin")
    ax.set_ylabel("normalized intensity")
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.3)
    plt.tight_layout()
    plt.show()


def main():
    print("[MAIN] Starting standard 1D OS-CFAR script")

    folder = "./radar_png"
    pattern = "*.png"
    max_frames = 1

    TRANSPOSE_IMAGE = False

    RANGE_BIN_LENGTH = 0.155
    AZIMUTH_OFFSET_DEG = 0.0

    # Standard 1D OS-CFAR params
    guard_r = 5
    ref_r = 300
    rank_ratio = 0.75
    alpha = 2.0

    show_background = True
    cart_resolution = 1.5
    max_range_m = None

    files, frames = load_png_frames(folder, pattern=pattern, max_frames=max_frames)
    if len(frames) == 0:
        raise RuntimeError(f"No PNG files found in {folder} with pattern {pattern}")

    proc_frames = []
    for img in frames:
        if TRANSPOSE_IMAGE:
            img = img.T
        proc_frames.append(img)

    print(f"[MAIN] Loaded {len(proc_frames)} frames")
    for i, img in enumerate(proc_frames):
        print(f"[MAIN] Frame {i}: shape={img.shape}, min={img.min():.4f}, max={img.max():.4f}")

    for i, image in enumerate(proc_frames):
        frame_name = os.path.basename(files[i])
        print("=" * 70)
        print(f"[MAIN] Processing frame {i+1}/{len(proc_frames)}: {frame_name}")

        det_map, thr_map = os_cfar_1d_standard(
            image=image,
            guard_r=guard_r,
            ref_r=ref_r,
            rank_ratio=rank_ratio,
            alpha=alpha,
            debug=True,
        )

        print_detection_analysis(det_map, RANGE_BIN_LENGTH)

        # Inspect one representative azimuth: the one with most detections
        az_idx = int(np.argmax(det_map.sum(axis=1)))
        debug_one_azimuth(
            image=image,
            det_map=det_map,
            thr_map=thr_map,
            azimuth_index=az_idx,
            guard_r=guard_r,
            ref_r=ref_r,
            rank_ratio=rank_ratio,
            alpha=alpha,
        )

        visualize_cartesian(
            image=image,
            det_map=det_map,
            title=f"Standard 1D OS-CFAR\n{frame_name}",
            range_bin_length=RANGE_BIN_LENGTH,
            azimuth_offset_deg=AZIMUTH_OFFSET_DEG,
            show_background=show_background,
            cart_resolution=cart_resolution,
            max_range_m=max_range_m,
            point_size=3,
        )


if __name__ == "__main__":
    main()