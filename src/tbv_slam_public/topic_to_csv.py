#!/usr/bin/env python3

import rospy
import csv
import os
from nav_msgs.msg import Path
from datetime import datetime

class PoseToTUM:
    def __init__(self, topic_name, output_file):
        self.output_file = output_file
        self.file = None
        self.writer = None
        
        # Create output directory if it doesn't exist
        os.makedirs(os.path.dirname(output_file) if os.path.dirname(output_file) else '.', exist_ok=True)
        
        # Open CSV file and write header
        self.file = open(self.output_file, 'w', newline='')
        self.writer = csv.writer(self.file, delimiter=' ')
        
        # TUM header (optional but recommended)
        self.writer.writerow(['# timestamp tx ty tz qx qy qz qw'])
        
        # Subscribe to the topic
        self.sub = rospy.Subscriber(topic_name, Path, self.callback, queue_size=100)
        
        rospy.loginfo(f"Subscribed to {topic_name}")
        rospy.loginfo(f"Saving to TUM file: {output_file}")

    def callback(self, msg):
        try:
            # msg is a nav_msgs/Path with multiple poses
            for pose_stamped in msg.poses:
                # Convert ROS time to TUM timestamp (seconds with nanosecond precision)
                timestamp = pose_stamped.header.stamp.to_sec()
                
                # Extract pose
                px = pose_stamped.pose.position.x
                py = pose_stamped.pose.position.y
                pz = pose_stamped.pose.position.z
                
                qx = pose_stamped.pose.orientation.x
                qy = pose_stamped.pose.orientation.y
                qz = pose_stamped.pose.orientation.z
                qw = pose_stamped.pose.orientation.w
                
                # Write to CSV in TUM format
                self.writer.writerow([f"{timestamp:.9f}", px, py, pz, qx, qy, qz, qw])
        
        except Exception as e:
            rospy.logerr(f"Error processing message: {e}")

    def shutdown(self):
        if self.file:
            self.file.close()
            rospy.loginfo(f"Finished. Data saved to {self.output_file}")


if __name__ == "__main__":
    rospy.init_node('pose_to_tum', anonymous=True)
    
    # ========================= CONFIGURATION =========================
    TOPIC_NAME = "/tbv_slam/gt_path"          # ← CHANGE THIS
    OUTPUT_CSV = "gt_trajectory_tum.txt"        # You can use .txt or .csv
    # ================================================================
    
    converter = PoseToTUM(TOPIC_NAME, OUTPUT_CSV)
    
    try:
        rospy.spin()
    except rospy.ROSInterruptException:
        pass
    finally:
        converter.shutdown()