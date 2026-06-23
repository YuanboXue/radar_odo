#include <opencv2/ml.hpp>
#include "cfear_radarodometry/radar_driver.h"

namespace CFEAR_Radarodometry {



filtertype Str2filter(const std::string& str){
  if (str=="CA-CFAR")
    return filtertype::CACFAR;
  else if (str == "GMM") // GMM option
    return filtertype::GMM;
  else
    return filtertype::kstrong;

}

std::string Filter2str(const filtertype& filter){
  switch (filter){
  case filtertype::CACFAR: return "CA-CFAR";
  case filtertype::GMM:    return "GMM";
  case kstrong: return "kstrong";
  }
  return "kstrong";
  // return "GMM";
}

radarDriver::radarDriver(const Parameters& pars, bool disable_callback):par(pars),nh_("~"), it(nh_) {


  min_distance_sqrd = par.min_distance*par.min_distance;
  pub_filtered_ = nh_.advertise<pcl::PointCloud<pcl::PointXYZI>>(par.topic_filtered, 1000);
  pub_peaks_ = nh_.advertise<pcl::PointCloud<pcl::PointXYZI>>(par.topic_filtered+"_peaks", 1000);

  if(!disable_callback){
    if(par.dataset=="oxford")
      sub = nh_.subscribe<sensor_msgs::Image>("/Navtech/Polar", 1000, &radarDriver::CallbackOxford, this);
    else
      sub = nh_.subscribe<sensor_msgs::Image>("/Navtech/Polar", 1000, &radarDriver::Callback, this);
  }
}

void radarDriver::InitAngles(){
  sin_values.resize(par.azimuths);
  cos_values.resize(par.azimuths);
  for (int i=0;i<par.azimuths;i++){
    float theta=(float)(i+1)*2*M_PI/par.azimuths;
    sin_values[i]=std::sin(theta);
    cos_values[i]=std::cos(theta);
  }
}

void radarDriver::Process(){

  cloud_filtered_ = pcl::PointCloud<pcl::PointXYZI>::Ptr(new pcl::PointCloud<pcl::PointXYZI>());
  cloud_filtered_peaks_ = pcl::PointCloud<pcl::PointXYZI>::Ptr(new pcl::PointCloud<pcl::PointXYZI>());
  if(par.filter_type_ == filtertype::CACFAR) {
    cout<<"window: "<<par.window_size<<", par:false alarm:"<<par.false_alarm_rate<<", par:nb_guard:"<<par.nb_guard_cells<<endl;
    AzimuthCACFAR filter(par.window_size, par.false_alarm_rate, par.nb_guard_cells, par.range_res, par.z_min , par.min_distance, 400.0);
    filter.getFilteredPointCloud(cv_polar_image, cloud_filtered_);
  }

  // GMM
  else if(par.filter_type_ == filtertype::GMM) {
    // 1. Collect all "strong" pixels as training data for GMM
    std::vector<cv::Vec2f> samples;
    for (int i = 0; i < par.azimuths; i++) {
        for (int j = 0; j < cv_polar_image->image.rows; j++) {
            float intensity = cv_polar_image->image.at<uchar>(j, i);
            if (intensity > par.z_min) {
                float range = j * par.range_res;
                if (range < par.min_distance || range > par.max_distance) continue;
                
                // Convert to Cartesian (X, Y) for spatial clustering
                samples.push_back(cv::Vec2f(range * cos_values[i], range * sin_values[i]));
            }
        }
    }

    if (!samples.empty()) {
        cv::Mat samples_mat(samples.size(), 2, CV_32F, samples.data());
        cv::Ptr<cv::ml::EM> em_model = cv::ml::EM::create();
        em_model->setClustersNumber(par.gmm_num_clusters);
        em_model->setCovarianceMatrixType(cv::ml::EM::COV_MAT_GENERIC);
        
        // 2. Train the GMM
        em_model->trainEM(samples_mat);

        // 3. Extract and Filter the Gaussians
        cv::Mat means = em_model->getMeans();
        cv::Mat weights = em_model->getWeights();

        // Fix: Create the vector first, then let the model fill it
        std::vector<cv::Mat> covs;
        em_model->getCovs(covs); // This is the syntax OpenCV 4 requires

        for (int k = 0; k < means.rows; k++) {
            // Calculate eigenvalues of the covariance matrix Sigma
            cv::Mat eigenvalues;
            cv::eigen(covs[k], eigenvalues);
            float lambda_1 = eigenvalues.at<float>(0); // Major axis
            float lambda_2 = eigenvalues.at<float>(1); // Minor axis

            // MARINE ENHANCEMENT: 
            // Sea clutter is "blobby" (high lambda_1 and lambda_2).
            // Stable landmarks are "points" or "lines" (low lambda_2).
            if (lambda_1 < par.gmm_clutter_threshold) { 
                pcl::PointXYZI p;
                p.x = means.at<float>(k, 0);
                p.y = means.at<float>(k, 1);
                p.z = 0;
                p.intensity = weights.at<double>(k) * 255; // Use probability as intensity
                cloud_filtered_->push_back(p);
            }
        }
    }
}


  else{
    StructuredKStrongest filt(cv_polar_image, par.z_min, par.k_strongest, par.min_distance, par.range_res);
    filt.getPeaksFilteredPointCloud(cloud_filtered_, false);
    filt.getPeaksFilteredPointCloud(cloud_filtered_peaks_, true);
  }
  //Fill header

  cloud_filtered_peaks_->header.frame_id = cloud_filtered_->header.frame_id = par.radar_frameid;
  const ros::Time tstamp = cv_polar_image->header.stamp;
  pcl_conversions::toPCL(tstamp, cloud_filtered_peaks_->header.stamp);
  pcl_conversions::toPCL(tstamp, cloud_filtered_->header.stamp );

  pub_filtered_.publish(cloud_filtered_);
  pub_peaks_.publish(cloud_filtered_peaks_);


}
  void radarDriver::Callback(const sensor_msgs::ImageConstPtr &radar_image_polar){
    if(radar_image_polar==NULL){
      cerr<<"Radar image NULL"<<endl;
      exit(0);
    }
    ros::Time t0 = ros::Time::now();
    cv_polar_image = cv_bridge::toCvCopy(radar_image_polar, sensor_msgs::image_encodings::MONO8);
    cv_polar_image->header.stamp = radar_image_polar->header.stamp.toSec() < 0.001 ? ros::Time::now() : radar_image_polar->header.stamp; //rosparam set use_sim_time true
    cv::resize(cv_polar_image->image,cv_polar_image->image,cv::Size(), 1, 1, cv::INTER_NEAREST);
    uint16_t bins = cv_polar_image->image.rows;
    rotate(cv_polar_image->image, cv_polar_image->image, cv::ROTATE_90_COUNTERCLOCKWISE);
    Process();
    ros::Time t1 = ros::Time::now();
    CFEAR_Radarodometry::timing.Document("Filtering",CFEAR_Radarodometry::ToMs(t1-t0));


  }

  /*Assumptions:
       *
       * TYPE_8UC1
       * Rows azimuth
       * Cols Range, from left (rmin) to right (rmax)
       *
       * */
  void radarDriver::CallbackOxford(const sensor_msgs::ImageConstPtr &radar_image_polar)
  {
    if(radar_image_polar==NULL){
      cerr<<"Radar image NULL"<<endl;
      exit(0);
    }
    ros::Time t0 = ros::Time::now();

    cv_polar_image = cv_bridge::toCvCopy(radar_image_polar, sensor_msgs::image_encodings::TYPE_8UC1);
    cv_polar_image->header.stamp = radar_image_polar->header.stamp.toSec() < 0.001 ? ros::Time::now() : radar_image_polar->header.stamp;; //rosparam set use_sim_time true
    Process();
    ros::Time t1 = ros::Time::now();
    CFEAR_Radarodometry::timing.Document("Filtering",CFEAR_Radarodometry::ToMs(t1-t0));

    // Implementation (1)
    //CFEAR_Radarodometry::kstrongLookup filter(par.k_strongest, par.z_min,par.range_res,par.min_distance);
    //filter.getFilteredPointCloud(cv_polar_image, cloud_filtered);

    //Implementation (2)
    //CFEAR_Radarodometry::k_strongest_filter(cv_polar_image, cloud_filtered, par.k_strongest, par.z_min, par.range_res, par.min_distance);

    //Implementation (3)
    //StructuredKStrongest filt(cv_polar_image, par.z_min, par.k_strongest, par.min_distance, par.range_res);
    //filt.getPeaksFilteredPointCloud(cloud_filtered, false);



    //   static ros::NodeHandle nh("~");
      /* For figures presnted in CFEAR Radarodometry - Lidar-levle localization with radar
       * For visualization of k=1,12,40. Fig.3 in paper.
       *
    static ros::Publisher pub1 = nh.advertise<pcl::PointCloud<pcl::PointXYZI>>("kstrong1", 100);
    static ros::Publisher pub12 = nh.advertise<pcl::PointCloud<pcl::PointXYZI>>("kstrong12", 100);
    static ros::Publisher pub40 = nh.advertise<pcl::PointCloud<pcl::PointXYZI>>("kstrong40", 100);

    pcl::PointCloud<pcl::PointXYZI>::Ptr cloud_filtered1 = pcl::PointCloud<pcl::PointXYZI>::Ptr(new pcl::PointCloud<pcl::PointXYZI>());
    StructuredKStrongest filt1(cv_polar_image, par.z_min, 1, par.min_distance, par.range_res);
    filt1.getPeaksFilteredPointCloud(cloud_filtered1, false);
    for(auto && p : cloud_filtered1->points)
      p.z = 2;

    pcl::PointCloud<pcl::PointXYZI>::Ptr cloud_filtered12 = pcl::PointCloud<pcl::PointXYZI>::Ptr(new pcl::PointCloud<pcl::PointXYZI>());
    StructuredKStrongest filt12(cv_polar_image, par.z_min, 12, par.min_distance, par.range_res);
    filt12.getPeaksFilteredPointCloud(cloud_filtered12, false);
    for(auto && p : cloud_filtered12->points)
      p.z = 1;

    pcl::PointCloud<pcl::PointXYZI>::Ptr cloud_filtered40 = pcl::PointCloud<pcl::PointXYZI>::Ptr(new pcl::PointCloud<pcl::PointXYZI>());
    StructuredKStrongest filt40(cv_polar_image, par.z_min, 40, par.min_distance, par.range_res);
    filt40.getPeaksFilteredPointCloud(cloud_filtered40, false);

    cloud_filtered1->header.frame_id = cloud_filtered12->header.frame_id = cloud_filtered40->header.frame_id = "world";
    pub1.publish(*cloud_filtered1);
    pub12.publish(*cloud_filtered12);
    pub40.publish(*cloud_filtered40);
    Eigen::Affine3d T = Eigen::Affine3d::Identity();
    CFEAR_Radarodometry::MapNormalPtr Pcurrent = CFEAR_Radarodometry::MapNormalPtr(new MapPointNormal(cloud_filtered12, 3.0, Eigen::Vector2d(0,0), true, false));
    MapPointNormal::PublishMap("/current_normals_k12",Pcurrent,T, "world", 0);
    CFEAR_Radarodometry::MapNormalPtr Pcurrent2 = CFEAR_Radarodometry::MapNormalPtr(new MapPointNormal(cloud_filtered40, 3.0, Eigen::Vector2d(0,0), true, false));
    MapPointNormal::PublishMap("/current_normals_k40", Pcurrent2, T, "world", 0);
    char c = std::getchar();
    */
  }

  void radarDriver::CallbackOffline(const sensor_msgs::ImageConstPtr& radar_image_polar,  pcl::PointCloud<pcl::PointXYZI>::Ptr& cloud, pcl::PointCloud<pcl::PointXYZI>::Ptr& cloud_peaks){

    if(par.dataset=="oxford")
      CallbackOxford(radar_image_polar);
    else
      Callback(radar_image_polar);

    cloud = cloud_filtered_;
    cloud->header = cloud_filtered_->header;
    cloud_peaks = cloud_filtered_peaks_;
    cloud_peaks->header = cloud_filtered_peaks_->header;


  }

}
