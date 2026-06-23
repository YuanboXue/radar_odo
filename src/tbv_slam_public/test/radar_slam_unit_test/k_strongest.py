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
    """
    point = (bearing, range_bin, intensity)
    Keep only top-k strongest by intensity, descending.
    """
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
    Original plain k-strongest logic from the pipeline.

    image: normalized float image in [0,1]
    We convert back to uint8-like intensity for matching the original uchar logic.
    """
    t0 = time.time()

    # Match original uchar-style processing
    image_u8 = np.clip(image * 255.0, 0, 255).astype(np.uint8)

    rows, cols = image_u8.shape
    det_map = np.zeros_like(image_u8, dtype=np.uint8)

    min_distance_sq = min_distance * min_distance

    if debug:
        print("[KSTRONG] Starting original k-strongest")
        print(f"[KSTRONG] image shape = {image_u8.shape}")
        print(f"[KSTRONG] z_min={z_min}, k_strongest={k_strongest}, min_distance={min_distance}")

    total_points = 0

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

        total_points += len(strongest)

    elapsed = time.time() - t0
    if debug:
        print(f"[KSTRONG] Finished in {elapsed:.2f}s")
        print(f"[KSTRONG] detections = {int(det_map.sum())}")
        print(f"[KSTRONG] total selected points = {total_points}")

    return det_map


def polar_detections_to_cartesian(
    det_map,
    image=None,
    range_bin_length=0.155,
    azimuth_offset_deg=0.0,
    use_pixel_intensity_as_color=False,
    max_points=None,
):
    """
    Convert polar detection map to Cartesian point coordinates.

    det_map shape: [azimuth, range]
    image shape:   [azimuth, range] (optional, for coloring by intensity)

    Returns:
        x, y, c
    """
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
    """
    Very simple nearest-neighbor polar-to-Cartesian image projection
    for visualization background.

    image shape: [azimuth, range]
    Returns:
        cart_img, extent
    """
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
    """
    Show detections in Cartesian space.
    """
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
        max_points=30000,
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


def main():
    # =========================================================
    # USER SETTINGS
    # =========================================================
    print("[MAIN] Starting script")
    folder = "./radar_png"
    pattern = "*.png"
    max_frames = 10

    # If your PNG loads as [range, azimuth], set this True
    TRANSPOSE_IMAGE = False

    # Radar parameters
    RANGE_BIN_LENGTH = 0.155
    AZIMUTH_OFFSET_DEG = 0.0

    # Original k-strongest parameters
    z_min = 40
    k_strongest = 12
    min_distance = 3.0

    # Visualization
    show_background = True
    cart_resolution = 1.5
    max_range_m = None

    # =========================================================
    # LOAD
    # =========================================================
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

    # =========================================================
    # RUN ORIGINAL K-STRONGEST
    # =========================================================
    det_maps = []

    for image in proc_frames:
        det_map = k_strongest_original(
            image=image,
            z_min=z_min,
            k_strongest=k_strongest,
            range_bin_length=RANGE_BIN_LENGTH,
            min_distance=min_distance,
            debug=True,
        )
        det_maps.append(det_map)

    # =========================================================
    # VISUALIZE
    # =========================================================
    for i, image in enumerate(proc_frames):
        frame_name = os.path.basename(files[i])

        visualize_cartesian(
            image=image,
            det_map=det_maps[i],
            title=f"Original k-strongest\n{frame_name}",
            range_bin_length=RANGE_BIN_LENGTH,
            azimuth_offset_deg=AZIMUTH_OFFSET_DEG,
            show_background=show_background,
            cart_resolution=cart_resolution,
            max_range_m=max_range_m,
        )


if __name__ == "__main__":
    main()