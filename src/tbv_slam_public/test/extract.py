import rosbag
import cv2
import numpy as np
from cv_bridge import CvBridge

# Configuration
BAG_FILE = '/home/xyb/Documents/oxford-eval-sequences/2019-01-10-12-32-52-radar-oxford-10k/radar/2019-01-10-12-32-52-radar-oxford-10k.bag'
TOPIC = '/Navtech/Polar'
OUTPUT_DIR = '/home/xyb/tbv_ws/src/tbv_slam_public/test/radar_samples'
NUM_IMAGES = 5  # Number of images to extract

bridge = CvBridge()

def polar_to_cartesian(polar_img, cart_size=800):
    """
    Converts Oxford Radar polar image to Cartesian.
    Rows = Azimuths, Cols = Range Bins
    """
    h, w = polar_img.shape[:2]
    # Center of the Cartesian image
    center = (cart_size / 2, cart_size / 2)
    # The maximum range corresponds to the width of the polar image
    max_range = cart_size / 2
    
    # We use warpPolar in REMAP_INVERSE mode to go from Cartesian space 
    # back to the Polar data source.
    cart_img = cv2.warpPolar(
        polar_img, 
        (cart_size, cart_size), 
        center, 
        max_range, 
        cv2.WARP_INVERSE_MAP + cv2.WARP_POLAR_LINEAR + cv2.INTER_LINEAR
    )
    
    # Oxford data is often rotated 90 degrees; rotate if necessary
    cart_img = cv2.rotate(cart_img, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return cart_img

with rosbag.Bag(BAG_FILE, 'r') as bag:
    count = 0
    for topic, msg, t in bag.read_messages(topics=[TOPIC]):
        if count >= NUM_IMAGES:
            break
            
        # 1. Extract Polar
        cv_polar = bridge.imgmsg_to_cv2(msg, desired_encoding='passthrough')
        
        # 2. Convert to Cartesian
        cv_cartesian = polar_to_cartesian(cv_polar)
        
        # Save results
        cv2.imwrite(f"{OUTPUT_DIR}polar_{count}.png", cv_polar)
        cv2.imwrite(f"{OUTPUT_DIR}cartesian_{count}.png", cv_cartesian)
        
        print(f"Processed image {count}")
        count += 1