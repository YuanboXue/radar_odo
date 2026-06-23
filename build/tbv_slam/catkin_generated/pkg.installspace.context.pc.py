# generated from catkin/cmake/template/pkg.context.pc.in
CATKIN_PACKAGE_PREFIX = ""
PROJECT_PKG_CONFIG_INCLUDE_DIRS = "${prefix}/include".split(';') if "${prefix}/include" != "" else []
PROJECT_CATKIN_DEPENDS = "roscpp;laser_geometry;sensor_msgs;tf_conversions;tf;geometry_msgs;eigen_conversions;pcl_ros;cfear_radarodometry;place_recognition_radar;alignment_checker".replace(';', ' ')
PKG_CONFIG_LIBRARIES_WITH_PREFIX = "-ltbv_slam".split(';') if "-ltbv_slam" != "" else []
PROJECT_NAME = "tbv_slam"
PROJECT_SPACE_DIR = "/root/tbv_ws/install"
PROJECT_VERSION = "0.0.0"
