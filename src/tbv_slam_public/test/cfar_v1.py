import cv2
import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import uniform_filter

def get_clean_cartesian_sweep(polar_img, guard_size=2, train_size=10, alpha=3.5, resolution=0.0432):
    # 1. CFAR on Polar Data (No circular boundaries here)
    mask = ca_cfar_2d(polar_img, guard_size, train_size, alpha)
    
    # 2. Extract only valid detections
    a_idxs, d_idxs = np.where(mask > 0)
    
    # 3. Project to Metric Cartesian
    Na, Nr = polar_img.shape
    thetas = 2.0 * np.pi * a_idxs / Na
    px = d_idxs * resolution * np.cos(thetas)
    py = d_idxs * resolution * np.sin(thetas)
    
    # 4. Create a "Clean" Visualization Image
    # Determine bounds based on max range
    max_dim = int(Nr * resolution)
    side_px = 800 # Output image size
    scale = side_px / (2 * max_dim)
    
    sweep_img = np.zeros((side_px, side_px, 3), dtype=np.uint8)
    
    # Convert metric (meters) to image coordinates (pixels)
    cx, cy = side_px // 2, side_px // 2
    img_x = (px * scale + cx).astype(np.int32)
    img_y = (py * scale + cy).astype(np.int32)
    
    # Clip to ensure they stay within the image bounds
    valid = (img_x >= 0) & (img_x < side_px) & (img_y >= 0) & (img_y < side_px)
    
    # Draw only the filtered detections
    sweep_img[img_y[valid], img_x[valid]] = [0, 255, 0] # Green detections
    
    return sweep_img

def ca_cfar_2d(image, guard_size, train_size, threshold_factor):
    """
    Applies 2D CA-CFAR to a Cartesian radar image.
    """
    # Convert to float for calculations
    img = image.astype(np.float32)
    
    # Calculate sizes
    t_w = 2 * (train_size + guard_size) + 1  # Total window width
    g_w = 2 * guard_size + 1                 # Guard window width
    
    # Sum of the training + guard + CUT area
    sum_total = uniform_filter(img, size=t_w, mode='constant') * (t_w**2)
    
    # Sum of the guard + CUT area
    sum_guard = uniform_filter(img, size=g_w, mode='constant') * (g_w**2)
    
    # Average noise power in training cells only
    num_train_cells = (t_w**2) - (g_w**2)
    p_noise = (sum_total - sum_guard) / num_train_cells
    
    # Detection mask: CUT > (noise * alpha)
    mask = img > (p_noise * threshold_factor)
    
    return mask.astype(np.uint8) * 255

# --- Visualization ---
# Load one of your extracted images
img_path = '/home/xyb/tbv_ws/src/tbv_slam_public/test/radar_samplescartesian_0.png'
raw_polar = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

# Apply filter
# cfar_mask = ca_cfar_2d(raw_img, guard_size=2, train_size=10, threshold_factor=1.5)

# Cleaned image (keeping original intensity where mask is true)
# cleaned_img = cv2.bitwise_and(raw_img, raw_img, mask=cfar_mask)

# Plotting
# plt.figure(figsize=(15, 5))
# plt.subplot(131), plt.imshow(raw_img, cmap='gray'), plt.title('Original Cartesian')
# plt.subplot(132), plt.imshow(cfar_mask, cmap='jet'), plt.title('CFAR Detection Mask')
# plt.subplot(133), plt.imshow(cleaned_img, cmap='gray'), plt.title('Filtered Output')
# plt.show()

if raw_polar is None:
    print("Error: Could not find Polar image.")
else:
    # 2. GENERATE THE CLEAN SWEEP
    # This function now does the CFAR and the Projection in one go.
    clean_sweep = get_clean_cartesian_sweep(
        raw_polar, 
        guard_size=2, 
        train_size=10, 
        alpha=2.0,         # Increased slightly to be more selective
        resolution=0.0432  # Oxford Radar resolution
    )

    # 3. RE-CREATE THE MASK FOR PLOTTING (Optional, for your subplot 132)
    # Just to see the intermediate CFAR step in polar space
    polar_mask = ca_cfar_2d(raw_polar, 2, 10, 2.5)

    # Plotting
    plt.figure(figsize=(15, 5))
    plt.subplot(131), plt.imshow(raw_polar, aspect='auto', cmap='gray'), plt.title('Raw Polar Data')
    plt.subplot(132), plt.imshow(polar_mask, aspect='auto', cmap='jet'), plt.title('CFAR Mask (Polar Space)')
    plt.subplot(133), plt.imshow(clean_sweep), plt.title('Clean Cartesian Sweep')
    plt.show()