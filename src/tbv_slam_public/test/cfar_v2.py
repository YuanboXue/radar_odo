import cv2
import numpy as np
import os
from scipy.ndimage import uniform_filter

def ca_cfar_2d(image, guard_size, train_size, threshold_factor):
    img = image.astype(np.float32)
    t_w = 2 * (train_size + guard_size) + 1
    g_w = 2 * guard_size + 1
    
    sum_total = uniform_filter(img, size=t_w, mode='reflect') * (t_w**2)
    sum_guard = uniform_filter(img, size=g_w, mode='reflect') * (g_w**2)
    
    num_train_cells = (t_w**2) - (g_w**2)
    p_noise = (sum_total - sum_guard) / num_train_cells
    
    # Avoid division by zero/nan for very dark areas
    p_noise[p_noise < 1e-6] = 1e-6 
    
    mask = img > (p_noise * threshold_factor)
    return mask

def visualize_detections(raw_img, mask):
    # Convert Grayscale to BGR so we can use color (Red)
    overlay = cv2.cvtColor(raw_img, cv2.COLOR_GRAY2BGR)
    
    # Paint detected pixels RED [Blue, Green, Red]
    overlay[mask > 0] = [0, 0, 255] 
    
    # Optional: Blend the red with the original image for a 'glow' effect
    combined = cv2.addWeighted(cv2.cvtColor(raw_img, cv2.COLOR_GRAY2BGR), 0.7, overlay, 0.3, 0)
    return overlay

def area_filter(mask, min_pixels=5):
    # Find all connected "islands" of pixels
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    
    # Create an empty mask for the result
    filtered_mask = np.zeros_like(mask)
    
    # Loop through each island (label 0 is the background)
    for i in range(1, num_labels):
        area = stats[i, cv2.CC_STAT_AREA]
        if area >= min_pixels:
            filtered_mask[labels == i] = 255
            
    return filtered_mask

RESOLUTION = 0.0432  # meters per pixel (typical for Oxford/Navtech)
MIN_RANGE_METERS = 2.5 # The "Blind Zone" to remove USV self-reflections

# --- Visualization ---
# Load one of your extracted images
img_path = '/home/xyb/tbv_ws/src/tbv_slam_public/test/radar_samplescartesian_4.png'
raw_img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

# if raw_img is not None:
#     # 1. Run Filter
    # detection_mask = ca_cfar_2d(raw_img, guard_size=3, train_size=12, threshold_factor=1.6)
    
#     # 2. Generate Overlay
    # result_view = visualize_detections(raw_img, detection_mask)
    
#     # 3. Show Result
    # cv2.imshow("CFAR Detections (Red Highlights)", result_view)
    # cv2.waitKey(0)
    # cv2.destroyAllWindows()

if raw_img is not None:
    h, w = raw_img.shape
    
    # Create circular mask to remove black padding and circular boundary
    center = (w // 2, h // 2)
    radius = min(w, h) // 2 - 5  # Slightly inset to exclude edge artifacts
    
    # Create circular mask (white inside circle, black outside)
    circular_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.circle(circular_mask, center, radius, 255, -1)
    
    # NEW: Range Gate Mask (The "Donut Hole")
    # This removes everything inside the MIN_RANGE_METERS radius
    # range_gate_pixel_radius = int(MIN_RANGE_METERS / RESOLUTION)
    # range_gate_mask = np.ones((h, w), dtype=np.uint8) * 255
    # cv2.circle(range_gate_mask, center, range_gate_pixel_radius, 0, -1)

    # final_roi_mask = cv2.bitwise_and(circular_mask, range_gate_mask)
    # masked_img = cv2.bitwise_and(raw_img, raw_img, mask=final_roi_mask)

    # Apply circular mask to remove black padding
    masked_img = cv2.bitwise_and(raw_img, raw_img, mask=circular_mask)

    # 1. Run Filter (only on valid circular region)
    detection_mask = ca_cfar_2d(masked_img, guard_size=2, train_size=10, threshold_factor=1.6)

    # ---------------------------------------------------------
    # NEW STEP: Morphological Opening to remove speckle noise
    # ---------------------------------------------------------
    # Create a 3x3 kernel (removes noise smaller than 3x3 pixels)
    # Apply the Opening operation

    # FIX: Convert Boolean Mask to uint8 (0 or 255)
    # ---------------------------------------------------------
    detection_mask_uint8 = (detection_mask.astype(np.uint8)) * 255

    # Now the morphology function will work correctly
    kernel = np.ones((3, 3), np.uint8)
    # clean_mask = cv2.morphologyEx(detection_mask_uint8, cv2.MORPH_OPEN, kernel)
    # ---------------------------------------------------------

    clean_mask = area_filter(detection_mask_uint8, min_pixels=20)

    # 2. Generate Overlay
    # result_view = visualize_detections(masked_img, detection_mask)
    result_view = visualize_detections(masked_img, clean_mask)
    
    # 3. Add circular boundary visualization (black circle outline)
    cv2.circle(result_view, center, radius, (0, 0, 0), 11)
    
    # 4. Show Result
    cv2.imshow("CFAR Detections - Cartesian X,Y View (Circular Boundary Removed)", result_view)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
else:
    print(f"Could not load image from: {img_path}")
    print("Make sure the radar_samples directory exists with extracted images.")