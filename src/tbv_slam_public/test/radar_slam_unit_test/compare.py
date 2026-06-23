import os
import glob
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import time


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


def insert_strongest_k(strongest, point, k_strongest):
    if len(strongest) < k_strongest:
        strongest.append(point)
        strongest.sort(key=lambda p: p[2], reverse=True)
    else:
        if point[2] > strongest[-1][2]:
            strongest.append(point)
            strongest.sort(key=lambda p: p[2], reverse=True)
            strongest.pop()


def k_strongest_original(
    image,
    z_min=40,
    k_strongest=12,
    range_bin_length=0.155,
    min_distance=3.0,
    debug=True,
):
    """
    Original plain k-strongest logic.
    """
    t0 = time.time()

    image_u8 = np.clip(image * 255.0, 0, 255).astype(np.uint8)

    rows, cols = image_u8.shape
    det_map = np.zeros_like(image_u8, dtype=np.uint8)
    min_distance_sq = min_distance * min_distance

    if debug:
        print("[KSTRONG] Starting original k-strongest")
        print(f"[KSTRONG] image shape = {image_u8.shape}")
        print(f"[KSTRONG] z_min={z_min}, k_strongest={k_strongest}, min_distance={min_distance}")

    for bearing in range(rows):
        strongest = []

        if debug and (bearing % 20 == 0 or bearing == rows - 1):
            elapsed = time.time() - t0
            print(f"[KSTRONG] azimuth row {bearing+1}/{rows}  elapsed={elapsed:.2f}s")

        for i in range(cols):
            z = int(image_u8[bearing, i])

            if z > z_min:
                theta = ((bearing + 1.0) / rows) * 2.0 * np.pi
                x = range_bin_length * i * np.cos(theta)
                y = range_bin_length * i * np.sin(theta)

                if (x * x + y * y) > min_distance_sq:
                    point = (bearing, i, z)
                    insert_strongest_k(strongest, point, k_strongest)

        for bearing_idx, range_idx, intensity in strongest:
            det_map[bearing_idx, range_idx] = 1

    if debug:
        print(f"[KSTRONG] Finished in {time.time()-t0:.2f}s")
        print(f"[KSTRONG] detections = {int(det_map.sum())}")

    return det_map


def os_cfar_2d(
    image,
    guard_a=1,
    guard_r=3,
    ref_a=4,
    ref_r=12,
    rank_ratio=0.75,
    alpha=1.5,
    min_ref_cells=20,
    debug=True,
):
    """
    2D OS-CFAR on a polar radar image.
    """
    t0 = time.time()

    num_a, num_r = image.shape
    det_map = np.zeros_like(image, dtype=np.uint8)
    thr_map = np.zeros_like(image, dtype=np.float32)

    total_rows = num_a
    valid_range_count = max(0, num_r - 2 * ref_r)

    if debug:
        print("[CFAR] Starting OS-CFAR")
        print(f"[CFAR] image shape = {image.shape}")
        print(f"[CFAR] guard_a={guard_a}, guard_r={guard_r}, ref_a={ref_a}, ref_r={ref_r}")
        print(f"[CFAR] rank_ratio={rank_ratio}, alpha={alpha}")
        print(f"[CFAR] approx CUTs = {total_rows * valid_range_count}")

    for a0 in range(num_a):
        if debug and (a0 % 20 == 0 or a0 == num_a - 1):
            elapsed = time.time() - t0
            print(f"[CFAR] azimuth row {a0+1}/{num_a}  elapsed={elapsed:.2f}s")

        for r0 in range(ref_r, num_r - ref_r):
            refs = []

            for da in range(-ref_a, ref_a + 1):
                a = (a0 + da) % num_a

                for dr in range(-ref_r, ref_r + 1):
                    r = r0 + dr

                    in_guard = (abs(da) <= guard_a) and (abs(dr) <= guard_r)
                    is_cut = (da == 0 and dr == 0)

                    if in_guard or is_cut:
                        continue

                    refs.append(image[a, r])

            if len(refs) < min_ref_cells:
                continue

            refs = np.asarray(refs, dtype=np.float32)
            refs.sort()

            k = int(rank_ratio * (len(refs) - 1))
            z_k = refs[k]
            threshold = alpha * z_k
            thr_map[a0, r0] = threshold

            if image[a0, r0] > threshold:
                det_map[a0, r0] = 1

    if debug:
        print(f"[CFAR] Finished in {time.time()-t0:.2f}s")
        print(f"[CFAR] detections = {int(det_map.sum())}")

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


def visualize_comparison(
    image,
    det_map_k,
    det_map_os,
    frame_name,
    range_bin_length=0.155,
    azimuth_offset_deg=0.0,
    show_background=True,
    cart_resolution=1.5,
    max_range_m=None,
    point_size=3,
):
    fig, axes = plt.subplots(1, 2, figsize=(16, 8))

    if show_background:
        cart_img, extent = polar_image_to_cartesian_background(
            image=image,
            range_bin_length=range_bin_length,
            cart_resolution=cart_resolution,
            max_range_m=max_range_m,
            azimuth_offset_deg=azimuth_offset_deg,
        )

    # Left: original k-strongest
    if show_background:
        axes[0].imshow(cart_img, extent=extent, origin="lower", cmap="gray", aspect="equal")
    x, y, c = polar_detections_to_cartesian(
        det_map=det_map_k,
        image=image,
        range_bin_length=range_bin_length,
        azimuth_offset_deg=azimuth_offset_deg,
        use_pixel_intensity_as_color=True,
        max_points=30000,
    )
    if len(x) > 0:
        axes[0].scatter(x, y, c=c, s=point_size, cmap="autumn")
    axes[0].set_title(f"Original k-strongest\n{frame_name}")
    axes[0].set_xlabel("x [m]")
    axes[0].set_ylabel("y [m]")
    axes[0].set_aspect("equal")
    axes[0].grid(True, linestyle="--", alpha=0.3)

    # Right: OS-CFAR
    if show_background:
        axes[1].imshow(cart_img, extent=extent, origin="lower", cmap="gray", aspect="equal")
    x, y, c = polar_detections_to_cartesian(
        det_map=det_map_os,
        image=image,
        range_bin_length=range_bin_length,
        azimuth_offset_deg=azimuth_offset_deg,
        use_pixel_intensity_as_color=True,
        max_points=30000,
    )
    if len(x) > 0:
        axes[1].scatter(x, y, c=c, s=point_size, cmap="autumn")
    axes[1].set_title(f"OS-CFAR only\n{frame_name}")
    axes[1].set_xlabel("x [m]")
    axes[1].set_ylabel("y [m]")
    axes[1].set_aspect("equal")
    axes[1].grid(True, linestyle="--", alpha=0.3)

    plt.tight_layout()
    plt.show()


def main():
    print("[MAIN] Starting comparison script")

    folder = "./radar_png"
    pattern = "*.png"
    max_frames = 3

    TRANSPOSE_IMAGE = False

    RANGE_BIN_LENGTH = 0.155
    AZIMUTH_OFFSET_DEG = 0.0

    # k-strongest params
    z_min = 40
    k_strongest = 12
    min_distance = 3.0

    # OS-CFAR params
    guard_a = 1
    guard_r = 3
    ref_a = 4
    ref_r = 12
    rank_ratio = 0.92
    alpha = 3.0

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

        det_map_k = k_strongest_original(
            image=image,
            z_min=z_min,
            k_strongest=k_strongest,
            range_bin_length=RANGE_BIN_LENGTH,
            min_distance=min_distance,
            debug=True,
        )

        det_map_os, _ = os_cfar_2d(
            image=image,
            guard_a=guard_a,
            guard_r=guard_r,
            ref_a=ref_a,
            ref_r=ref_r,
            rank_ratio=rank_ratio,
            alpha=alpha,
            debug=True,
        )

        visualize_comparison(
            image=image,
            det_map_k=det_map_k,
            det_map_os=det_map_os,
            frame_name=frame_name,
            range_bin_length=RANGE_BIN_LENGTH,
            azimuth_offset_deg=AZIMUTH_OFFSET_DEG,
            show_background=show_background,
            cart_resolution=cart_resolution,
            max_range_m=max_range_m,
            point_size=3,
        )


if __name__ == "__main__":
    main()