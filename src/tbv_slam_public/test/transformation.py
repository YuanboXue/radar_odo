import cv2
import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import map_coordinates

def transform_radar_image(image_path, gamma, azimuth_range_deg=360.0):
    # 1. Load the image from the computer
    # Use cv2.IMREAD_UNCHANGED to keep original bit depth (e.g., 16-bit or 8-bit)
    polar_img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    
    if polar_img is None:
        print(f"Error: Could not load image at {image_path}")
        return

    # Dimensions: Rows = Azimuth (theta), Cols = Range (d)
    num_theta, num_range = polar_img.shape

    # 2. Define the Cartesian Grid
    # The maximum distance in meters is (number of range pixels * gamma)
    max_meters = num_range * gamma
    
    # Define the output resolution (e.g., 800x800 pixels)
    output_dim = 800 
    x = np.linspace(-max_meters, max_meters, output_dim)
    y = np.linspace(-max_meters, max_meters, output_dim)
    X, Y = np.meshgrid(x, y)

    # 3. Inverse Mapping (Cartesian -> Polar indices)
    # From your equation: px = d*gamma*cos(theta), py = d*gamma*sin(theta)
    # Therefore:
    # d = sqrt(px^2 + py^2) / gamma
    # theta = atan2(py, px)
    
    D_indices = np.sqrt(X**2 + Y**2) / gamma
    
    Theta = np.arctan2(Y, X) # Returns radians in range [-pi, pi]
    # Convert radians to degrees and normalize to [0, azimuth_range_deg]
    Theta_deg = np.degrees(Theta) % 360
    
    # Map degrees to the row indices of the image
    Theta_indices = (Theta_deg / azimuth_range_deg) * num_theta

    # 4. Remap pixels using interpolation
    # map_coordinates looks up the values in polar_img at the calculated indices
    cartesian_img = map_coordinates(
        polar_img, 
        [Theta_indices, D_indices], 
        order=1,             # Bilinear interpolation
        mode='constant',     # Areas outside the radar range become 0
        cval=0
    )

    return cartesian_img

# --- CONFIGURATION ---
file_path = "/home/xyb/tbv_ws/src/tbv_slam_public/test/radar_samplescartesian_0.png"  
gamma_value = 0.15                   # Meters per pixel (example)
total_angle = 360.0                  # Usually 360 for scanning radar

# Run transformation
result = transform_radar_image(file_path, gamma_value, total_angle)

# --- VISUALIZE ---
if result is not None:
    plt.figure(figsize=(8, 8))
    plt.imshow(result, cmap='viridis', extent=[-result.shape[0]/2, result.shape[0]/2, -result.shape[1]/2, result.shape[1]/2])
    plt.title("Cartesian Radar Map")
    plt.xlabel("Meters (X)")
    plt.ylabel("Meters (Y)")
    plt.colorbar(label='Intensity')
    plt.show()
