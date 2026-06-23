import numpy as np
import cv2
from scipy.ndimage import uniform_filter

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

def polar_to_point_cloud(polar_img, mask, resolution_gamma=0.0432):
    """
    Transforms detected pixels (d, a) into a metric Cartesian Point Cloud.
    """
    # 1. Get indices of detected pixels where mask is True
    # a_indices = azimuth (rows), d_indices = range (cols)
    a_indices, d_indices = np.where(mask > 0)
    
    Na, Nr = polar_img.shape
    
    # 2. Calculate theta for each detection
    # theta = 2 * pi * a / Na
    thetas = 2.0 * np.pi * a_indices / Na
    
    # 3. Apply the transformation formula
    # px = d * gamma * cos(theta)
    # py = d * gamma * sin(theta)
    px = d_indices * resolution_gamma * np.cos(thetas)
    py = d_indices * resolution_gamma * np.sin(thetas)
    pz = np.zeros_like(px) # Radar is usually 2D
    
    # Combine into a (N, 3) point cloud array
    points = np.vstack((px, py, pz)).T
    
    # Extract intensities for visualization (optional)
    intensities = polar_img[a_indices, d_indices] / 255.0
    
    return points, intensities

# --- Example Usage ---
img_path = '/home/xyb/tbv_ws/src/tbv_slam_public/test/radar_samplescartesian_0.png'
raw_img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

detection_mask = ca_cfar_2d(raw_img, guard_size=2, train_size=10, threshold_factor=2.0)

points, intensities = polar_to_point_cloud(raw_img, detection_mask)

import matplotlib.pyplot as plt
plt.figure(figsize=(8, 8))
plt.scatter(points[:, 0], points[:, 1], c=intensities, cmap='viridis', s=5)
plt.title('Detected Radar Points (Color = Intensity)')
plt.xlabel('X (meters)')
plt.ylabel('Y (meters)')
plt.axis('equal')
plt.colorbar(label='Normalized Intensity')
plt.show()