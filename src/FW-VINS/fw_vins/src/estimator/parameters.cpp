/*******************************************************
 * Copyright (C) 2019, Aerial Robotics Group, Hong Kong University of Science and Technology
 * 
 * This file is part of VINS.
 * 
 * Licensed under the GNU General Public License v3.0;
 * you may not use this file except in compliance with the License.
 *******************************************************/

#include "parameters.h"
#include "backend_options.h"
#include "../factor/flapping_model.h"
#include "../initial/structureless_initialization.h"
#include <cmath>
#include <cctype>
#include <set>

#include <stdexcept>
#include <yaml-cpp/yaml.h>

double INIT_DEPTH;
double MIN_PARALLAX;
Eigen::Vector3d ACC_N, ACC_W;
Eigen::Vector3d GYR_N, GYR_W;
int IMU_NOISE_IS_DENSITY;
double FOCAL_LENGTH = 460.0;
double FREQ;
int DIAGNOSTICS;
int MECHANISM_DIAGNOSTICS = 0;
int ABLATION_FORCE_OLDEST = 0;
int DELAYED_DEPTH_ADMISSION = 0, DEPTH_ADMISSION_DIAGNOSTICS = 0;
BackendOptions backend_options;

std::vector<Eigen::Matrix3d> RIC;
std::vector<Eigen::Vector3d> TIC;

Eigen::Vector3d G{0.0, 0.0, 9.8};

int USE_GPU;
int USE_GPU_ACC_FLOW;
int USE_GPU_CERES;

double BIAS_ACC_THRESHOLD;
double BIAS_GYR_THRESHOLD;
double SOLVER_TIME;
int NUM_ITERATIONS;
int ESTIMATE_EXTRINSIC;
int ESTIMATE_TD;
int ROLLING_SHUTTER;
std::string EX_CALIB_RESULT_PATH;
std::string VINS_RESULT_PATH;
std::string OUTPUT_FOLDER;
std::string IMU_TOPIC;
int ROW, COL;
double TD;
int NUM_OF_CAM;
int STEREO;
int USE_IMU;
int MULTIPLE_THREAD;
std::string IMAGE0_TOPIC, IMAGE1_TOPIC;
std::string FISHEYE_MASK;
std::vector<std::string> CAM_NAMES;
int MAX_CNT;
int MIN_DIST;
double F_THRESHOLD;
int SHOW_TRACK;
int FLOW_BACK;

Eigen::Vector3d readNoiseParameter(const cv::FileNode &node, const std::string &name)
{
    Eigen::Vector3d value;
    if (node.empty())
        throw std::runtime_error("missing IMU noise parameter: " + name);

    if (node.isSeq())
    {
        if (node.size() != 3)
            throw std::runtime_error(name + " must be a scalar or a three-axis vector");
        int index = 0;
        for (auto it = node.begin(); it != node.end(); ++it)
            value(index++) = static_cast<double>(*it);
    }
    else
    {
        value.setConstant(static_cast<double>(node));
    }

    if (!value.allFinite() || (value.array() < 0.0).any())
        throw std::runtime_error(name + " must contain finite, non-negative values");
    return value;
}

Eigen::Matrix4d readExtrinsic(const cv::FileNode &node, const std::string &name)
{
    cv::Mat cvTransform;
    node >> cvTransform;
    if (cvTransform.rows != 4 || cvTransform.cols != 4)
        throw std::runtime_error(name + " must be a 4x4 matrix");

    Eigen::Matrix4d transform;
    cv::cv2eigen(cvTransform, transform);
    if (!transform.allFinite())
        throw std::runtime_error(name + " contains non-finite values");

    const Eigen::Matrix3d rotation = transform.block<3, 3>(0, 0);
    const double orthogonalityError =
        (rotation.transpose() * rotation - Eigen::Matrix3d::Identity()).norm();
    if (orthogonalityError > 1e-5 || std::abs(rotation.determinant() - 1.0) > 1e-5 ||
        (transform.row(3) - Eigen::RowVector4d(0.0, 0.0, 0.0, 1.0)).norm() > 1e-9)
        throw std::runtime_error(name + " is not a valid rigid transform");
    return transform;
}

std::string calibrationPath(const std::string &configFile, const std::string &path)
{
    if (path.empty())
        throw std::runtime_error("calibration path is empty");
    if (path[0] == '/')
        return path;
    const auto slash = configFile.find_last_of('/');
    return (slash == std::string::npos ? "." : configFile.substr(0, slash)) + "/" + path;
}

std::pair<Eigen::Matrix4d, double> readKalibrCamera(const YAML::Node &root, int camera)
{
    const std::string name = "cam" + std::to_string(camera);
    const YAML::Node node = root[name];
    const YAML::Node rows = node["T_cam_imu"];
    if (!rows.IsSequence() || rows.size() != 4)
        throw std::runtime_error(name + " T_cam_imu must have four rows");
    Eigen::Matrix4d T;
    for (int r = 0; r < 4; ++r)
    {
        if (!rows[r].IsSequence() || rows[r].size() != 4)
            throw std::runtime_error(name + " T_cam_imu row must have four values");
        for (int c = 0; c < 4; ++c)
            T(r, c) = rows[r][c].as<double>();
    }
    const Eigen::Matrix3d R = T.block<3, 3>(0, 0);
    if (!T.allFinite() || (R.transpose() * R - Eigen::Matrix3d::Identity()).norm() > 1e-5 ||
        std::abs(R.determinant() - 1.0) > 1e-5 ||
        (T.row(3) - Eigen::RowVector4d(0, 0, 0, 1)).norm() > 1e-9)
        throw std::runtime_error(name + " T_cam_imu is not a rigid transform");
    const double shift = node["timeshift_cam_imu"].as<double>();
    if (!std::isfinite(shift))
        throw std::runtime_error(name + " timeshift_cam_imu is not finite");
    Eigen::Matrix4d inverse = Eigen::Matrix4d::Identity();
    inverse.block<3, 3>(0, 0) = R.transpose();
    inverse.block<3, 1>(0, 3) = -R.transpose() * T.block<3, 1>(0, 3);
    return {inverse, shift};
}

Eigen::Vector3d readAllanAxes(const cv::FileStorage &source, const char *sensor, const char *field)
{
    Eigen::Vector3d values;
    const char *axes[] = {"x-axis", "y-axis", "z-axis"};
    for (int i = 0; i < 3; ++i)
    {
        const cv::FileNode node = source[sensor][axes[i]][field];
        if (node.empty())
            throw std::runtime_error(std::string("missing Allan ") + sensor + "/" + axes[i] + "/" + field);
        values[i] = static_cast<double>(node);
    }
    if (!values.allFinite() || (values.array() < 0).any())
        throw std::runtime_error(std::string("invalid Allan noise: ") + field);
    return values;
}


template <typename T>
T readParam(rclcpp::Node::SharedPtr n, std::string name)
{
    T ans;
    if (n->get_parameter(name, ans))
    {
        ROS_INFO("Loaded %s: ", name);
        std::cout << ans << std::endl;
    }
    else
    {
        ROS_ERROR("Failed to load %s", name);
        rclcpp::shutdown();
    }
    return ans;
}

void readParameters(std::string config_file)
{
    RIC.clear();
    TIC.clear();
    CAM_NAMES.clear();

    FILE *fh = fopen(config_file.c_str(),"r");
    if(fh == NULL){
        throw std::runtime_error("config file does not exist: " + config_file);
    }
    fclose(fh);

    cv::FileStorage fsSettings(config_file, cv::FileStorage::READ);
    if(!fsSettings.isOpened())
    {
        throw std::runtime_error("failed to open config file: " + config_file);
    }

    // Fail on duplicate or misspelled feature keys instead of silently disabling a model.
    const std::set<std::string> flappingKeys{
        "flapping_preintegration_enabled", "flapping_frequency_hz", "flapping_observer_window_s",
        "flapping_min_frequency_hz", "flapping_max_frequency_hz", "flapping_nuisance_fraction",
        "imu_clipping_limits", "imu_clipping_excess_prior_scale", "flapping_shared_boundary_samples"};
    const std::set<std::string> svdKeys{
        "multiframe_svd_enabled", "multiframe_svd_reprojection_px",
        "multiframe_svd_min_depth_m", "multiframe_svd_min_ray_cross_sq"};
    std::set<std::string> seenKeys;
    for (auto it = fsSettings.root().begin(); it != fsSettings.root().end(); ++it)
    {
        const std::string key = (*it).name();
        if (!seenKeys.insert(key).second)
            throw std::runtime_error("duplicate configuration key: " + key);
        if ((key.find("flapping_") == 0 || key.find("imu_clipping_") == 0) && !flappingKeys.count(key))
            throw std::runtime_error("unknown flapping/clipping option: " + key);
        if (key.find("multiframe_svd_") == 0 && !svdKeys.count(key))
            throw std::runtime_error("unknown multiframe SVD option: " + key);
        if (key.find("ablation_") == 0 && key != "ablation_force_oldest_marginalization")
            throw std::runtime_error("unknown ablation option: " + key);
        if (key.size() > 1 && key[0] == 'v' && std::isdigit(static_cast<unsigned char>(key[1])) && key.find('_') != std::string::npos)
            throw std::runtime_error("version-prefixed configuration key is obsolete: " + key + "; see config/FWAF-VID/README.md");
    }
    flapping::options = flapping::Options();
    auto readScalar = [&](const char *key, double &value)
    {
        const cv::FileNode node = fsSettings[key];
        if (node.empty()) return;
        if (!node.isInt() && !node.isReal())
            throw std::runtime_error(std::string(key) + " must be numeric");
        value = static_cast<double>(node);
    };
    double enabled = 0.;
    readScalar("flapping_preintegration_enabled", enabled);
    if (enabled != 0. && enabled != 1.)
        throw std::runtime_error("flapping_preintegration_enabled must be 0 or 1");
    flapping::options.enabled = enabled == 1.;
    auto readFlag = [&](const char *key, int fallback) {
        double value = fallback;
        readScalar(key, value);
        if(value != 0. && value != 1.)throw std::runtime_error(std::string(key)+" must be 0 or 1");
        return static_cast<int>(value);
    };
    flapping::options.shared_boundary_samples = readFlag("flapping_shared_boundary_samples", 1);
    ABLATION_FORCE_OLDEST = readFlag("ablation_force_oldest_marginalization", 0);
    MECHANISM_DIAGNOSTICS = readFlag("mechanism_diagnostics", 0);
    DELAYED_DEPTH_ADMISSION = readFlag("delayed_depth_admission", 0);
    DEPTH_ADMISSION_DIAGNOSTICS = readFlag("depth_admission_diagnostics", 0);
    readScalar("flapping_frequency_hz", flapping::options.frequency_hz);
    readScalar("flapping_observer_window_s", flapping::options.observer_window_s);
    readScalar("flapping_min_frequency_hz", flapping::options.min_frequency_hz);
    readScalar("flapping_max_frequency_hz", flapping::options.max_frequency_hz);
    readScalar("flapping_nuisance_fraction", flapping::options.nuisance_fraction);
    readScalar("imu_clipping_excess_prior_scale", flapping::options.clipping_excess_prior_scale);
    if (!fsSettings["imu_clipping_limits"].empty())
    {
        const cv::FileNode node = fsSettings["imu_clipping_limits"];
        if (!node.isSeq() || node.size() != 6)
            throw std::runtime_error("imu_clipping_limits requires six symmetric SI axis limits");
        int axis = 0;
        for (auto it = node.begin(); it != node.end(); ++it)
        {
            if (!(*it).isInt() && !(*it).isReal())
                throw std::runtime_error("imu_clipping_limits entries must be numeric");
            flapping::options.clipping_limits[axis++] = static_cast<double>(*it);
        }
    }
    flapping::options.validate();

    backend_options = BackendOptions{};
    auto readPositive = [&](const char *key, double &value) {
        readScalar(key, value);
        if (!std::isfinite(value) || value <= 0.)
            throw std::runtime_error(std::string(key) + " must be finite and positive");
    };
    // An old disabled option is safe to keep; its thresholds do not apply to SVD.
    if (readFlag("multiview_seed_enabled", 0))
        throw std::runtime_error("multiview_seed_enabled is obsolete; use multiframe_svd_enabled and the new thresholds");
    auto &svd = backend_options.multiframe_svd;
    svd.enabled = readFlag("multiframe_svd_enabled", 0);
    readPositive("multiframe_svd_reprojection_px", svd.reprojection_px);
    readPositive("multiframe_svd_min_depth_m", svd.min_depth_m);
    readPositive("multiframe_svd_min_ray_cross_sq", svd.min_ray_cross_sq);
    auto readLossType = [&](const char *key) {
        const cv::FileNode node = fsSettings[key];
        if (node.empty()) return LossType::Huber;
        if (node.isString()) {
            const std::string name = node.string();
            if (name == "none") return LossType::None;
            if (name == "huber") return LossType::Huber;
            if (name == "cauchy") return LossType::Cauchy;
            if (name == "soft_l1") return LossType::SoftL1;
        }
        throw std::runtime_error(std::string(key) + " must be none, huber, cauchy or soft_l1");
    };
    // ROS1 joint-Huber configurations specify scales but no kernel types.
    auto keyOrLegacy = [&](const char *key, const char *legacy) {
        if (fsSettings[legacy].empty()) return key;
        if (!fsSettings[key].empty())
            throw std::runtime_error(std::string("choose ") + key + " or " + legacy + ", not both");
        return legacy;
    };
    backend_options.loss_enabled = readFlag(keyOrLegacy("backend_loss_enabled", "combined_huber_enable"), 0);
    backend_options.imu_loss.type = readLossType("imu_loss_type");
    backend_options.visual_loss.type = readLossType("visual_loss_type");
    readPositive(keyOrLegacy("imu_loss_scale", "IMU_huber_value"), backend_options.imu_loss.scale);
    readPositive(keyOrLegacy("visual_loss_scale", "Visual_huber_value"), backend_options.visual_loss.scale);

    fsSettings["image0_topic"] >> IMAGE0_TOPIC;
    fsSettings["image1_topic"] >> IMAGE1_TOPIC;
    MAX_CNT = fsSettings["max_cnt"];
    MIN_DIST = fsSettings["min_dist"];
    F_THRESHOLD = fsSettings["F_threshold"];
    SHOW_TRACK = fsSettings["show_track"];
    FLOW_BACK = fsSettings["flow_back"];
    FREQ = fsSettings["freq"];
    if (!std::isfinite(FREQ) || FREQ < 0.0)
        throw std::runtime_error("freq must be finite and non-negative");
    DIAGNOSTICS = fsSettings["diagnostics"].empty() ? 0 : static_cast<int>(fsSettings["diagnostics"]);
    if (DIAGNOSTICS != 0 && DIAGNOSTICS != 1)
        throw std::runtime_error("diagnostics must be 0 or 1");

    const cv::FileNode camchainNode = fsSettings["kalibr_camchain"];
    std::string camchainFile;
    if (!camchainNode.empty())
    {
        if (!fsSettings["body_T_cam0"].empty() || !fsSettings["body_T_cam1"].empty() ||
            !fsSettings["T_cam_imu0"].empty() || !fsSettings["T_cam_imu1"].empty() ||
            !fsSettings["td"].empty())
            throw std::runtime_error("kalibr_camchain cannot be combined with inline extrinsics or td");
        camchainNode >> camchainFile;
    }

    cv::FileNode focalLengthNode = fsSettings["focal_length"];
    FOCAL_LENGTH = focalLengthNode.empty() ? 460.0 : static_cast<double>(focalLengthNode);
    if (!std::isfinite(FOCAL_LENGTH) || FOCAL_LENGTH <= 0.0)
        throw std::runtime_error("focal_length must be finite and positive");

    MULTIPLE_THREAD = fsSettings["multiple_thread"];

    USE_GPU = fsSettings["use_gpu"];
    USE_GPU_ACC_FLOW = fsSettings["use_gpu_acc_flow"];
    USE_GPU_CERES = fsSettings["use_gpu_ceres"];

    USE_IMU = fsSettings["imu"];
    structureless::readOptions(fsSettings);
    if (flapping::options.enabled && !USE_IMU)
        throw std::runtime_error("flapping_preintegration_enabled requires imu: 1");
    printf("USE_IMU: %d\n", USE_IMU);
    if(USE_IMU)
    {
        fsSettings["imu_topic"] >> IMU_TOPIC;
        printf("IMU_TOPIC: %s\n", IMU_TOPIC.c_str());
        const cv::FileNode allanNode = fsSettings["imu_allan"];
        const cv::FileNode kalibrImuNode = fsSettings["kalibr_imu"];
        if (!allanNode.empty() && !kalibrImuNode.empty())
            throw std::runtime_error("choose imu_allan or kalibr_imu, not both");
        if (!allanNode.empty() || !kalibrImuNode.empty())
        {
            if (!fsSettings["acc_n"].empty() || !fsSettings["acc_w"].empty() ||
                !fsSettings["gyr_n"].empty() || !fsSettings["gyr_w"].empty())
                throw std::runtime_error("imu_allan cannot be combined with acc_n/acc_w/gyr_n/gyr_w");
            std::string sourceFile;
            (allanNode.empty() ? kalibrImuNode : allanNode) >> sourceFile;
            const std::string path = calibrationPath(config_file, sourceFile);
            if (!allanNode.empty())
            {
                cv::FileStorage source(path, cv::FileStorage::READ);
                if (!source.isOpened())
                    throw std::runtime_error("cannot open Allan calibration: " + path);
                ACC_N = readAllanAxes(source, "Acc", "acc_n");
                ACC_W = readAllanAxes(source, "Acc", "acc_w");
                GYR_N = readAllanAxes(source, "Gyr", "gyr_n");
                GYR_W = readAllanAxes(source, "Gyr", "gyr_w");
                ROS_INFO("Allan three-axis densities: %s", path.c_str());
            }
            else
            {
                const YAML::Node imu = YAML::LoadFile(path)["imu0"];
                ACC_N.setConstant(imu["accelerometer_noise_density"].as<double>());
                ACC_W.setConstant(imu["accelerometer_random_walk"].as<double>());
                GYR_N.setConstant(imu["gyroscope_noise_density"].as<double>());
                GYR_W.setConstant(imu["gyroscope_random_walk"].as<double>());
                for (const auto &noise : {ACC_N, ACC_W, GYR_N, GYR_W})
                    if (!noise.allFinite() || (noise.array() < 0).any())
                        throw std::runtime_error("invalid Kalibr IMU density: " + path);
                ROS_INFO("Kalibr IMU scalar densities: %s", path.c_str());
            }
        }
        else
        {
            ACC_N = readNoiseParameter(fsSettings["acc_n"], "acc_n");
            ACC_W = readNoiseParameter(fsSettings["acc_w"], "acc_w");
            GYR_N = readNoiseParameter(fsSettings["gyr_n"], "gyr_n");
            GYR_W = readNoiseParameter(fsSettings["gyr_w"], "gyr_w");
        }
        if (flapping::options.enabled && ((ACC_N.array() <= 0.).any() || (GYR_N.array() <= 0.).any()))
            throw std::runtime_error("flapping preintegration requires strictly positive acc_n/gyr_n standard deviations");
        cv::FileNode noiseDensityNode = fsSettings["imu_noise_is_density"];
        const bool calibratedNoise = !allanNode.empty() || !kalibrImuNode.empty();
        IMU_NOISE_IS_DENSITY = noiseDensityNode.empty() ? (calibratedNoise ? 1 : 0) : static_cast<int>(noiseDensityNode);
        if (IMU_NOISE_IS_DENSITY != 0 && IMU_NOISE_IS_DENSITY != 1)
            throw std::runtime_error("imu_noise_is_density must be 0 or 1");
        if (calibratedNoise && IMU_NOISE_IS_DENSITY != 1)
            throw std::runtime_error("Allan/Kalibr noise must be used as continuous-time densities");
        G.z() = fsSettings["g_norm"];
        if (!std::isfinite(G.z()) || G.z() <= 0.0)
            throw std::runtime_error("g_norm must be finite and positive");
    }

    SOLVER_TIME = fsSettings["max_solver_time"];
    NUM_ITERATIONS = fsSettings["max_num_iterations"];
    MIN_PARALLAX = fsSettings["keyframe_parallax"];
    MIN_PARALLAX = MIN_PARALLAX / FOCAL_LENGTH;

    fsSettings["output_path"] >> OUTPUT_FOLDER;
    if (OUTPUT_FOLDER.empty())
        throw std::runtime_error("output_path must name a directory");

    NUM_OF_CAM = fsSettings["num_of_cam"];
    if (NUM_OF_CAM != 1 && NUM_OF_CAM != 2)
        throw std::runtime_error("num_of_cam must be 1 or 2");
    STEREO = NUM_OF_CAM == 2;
    if (IMAGE0_TOPIC.empty() || (STEREO && IMAGE1_TOPIC.empty()) || (USE_IMU && IMU_TOPIC.empty()))
        throw std::runtime_error("image0_topic and any enabled image1_topic/imu_topic must not be empty");
    if (svd.enabled && (STEREO || !USE_IMU || DELAYED_DEPTH_ADMISSION))
        throw std::runtime_error("multiframe_svd_enabled requires mono + IMU and no delayed_depth_admission");
    if (backend_options.usesImuLoss() && !USE_IMU)
        throw std::runtime_error("IMU loss requires imu: 1; use imu_loss_type: none for visual weighting only");
    if (DELAYED_DEPTH_ADMISSION && (STEREO || !USE_IMU))
        throw std::runtime_error("delayed_depth_admission prototype requires mono + IMU");
    if(structureless::options.enabled && (!USE_IMU || STEREO))
        throw std::runtime_error("structureless_initialization requires imu: 1 and num_of_cam: 1");
    if(structureless::options.enabled && ((ACC_N.array()<=0.).any() || (GYR_N.array()<=0.).any() ||
       (ACC_W.array()<=0.).any() || (GYR_W.array()<=0.).any()))
        throw std::runtime_error("structureless initialization requires positive measurement and bias noise");
    YAML::Node kalibr;
    const bool hasKalibr = !camchainNode.empty();
    if (hasKalibr)
    {
        const std::string path = calibrationPath(config_file, camchainFile);
        kalibr = YAML::LoadFile(path);
        ROS_INFO("Kalibr T_cam_imu and time offsets: %s", path.c_str());
    }

    ESTIMATE_EXTRINSIC = fsSettings["estimate_extrinsic"];
    if (hasKalibr && ESTIMATE_EXTRINSIC == 2)
        throw std::runtime_error("kalibr_camchain requires estimate_extrinsic 0 or 1");
    if (ESTIMATE_EXTRINSIC == 2)
    {
        ROS_WARN("have no prior about extrinsic param, calibrate extrinsic param");
        RIC.push_back(Eigen::Matrix3d::Identity());
        TIC.push_back(Eigen::Vector3d::Zero());
        EX_CALIB_RESULT_PATH = OUTPUT_FOLDER + "/extrinsic_parameter.csv";
    }
    else 
    {
        if ( ESTIMATE_EXTRINSIC == 1)
        {
            ROS_WARN(" Optimize extrinsic param around initial guess!");
            EX_CALIB_RESULT_PATH = OUTPUT_FOLDER + "/extrinsic_parameter.csv";
        }
        if (ESTIMATE_EXTRINSIC == 0)
            ROS_WARN(" fix extrinsic param ");

        const cv::FileNode kalibrMatrix = fsSettings["T_cam_imu0"];
        if (!kalibrMatrix.empty() && !fsSettings["body_T_cam0"].empty())
            throw std::runtime_error("choose T_cam_imu0 or body_T_cam0, not both");
        const Eigen::Matrix4d T = hasKalibr ? readKalibrCamera(kalibr, 0).first :
            (!kalibrMatrix.empty() ? readExtrinsic(kalibrMatrix, "T_cam_imu0").inverse().eval() :
             readExtrinsic(fsSettings["body_T_cam0"], "body_T_cam0"));
        RIC.push_back(T.block<3, 3>(0, 0));
        TIC.push_back(T.block<3, 1>(0, 3));
    } 
    
    printf("camera number %d\n", NUM_OF_CAM);


    const std::size_t pn = config_file.find_last_of('/');
    const std::string configPath = pn == std::string::npos ? "." : config_file.substr(0, pn);
    const auto cameraPath = [&configPath](const std::string &path) {
        return !path.empty() && path.front() == '/' ? path : configPath + "/" + path;
    };
    
    std::string cam0Calib;
    fsSettings["cam0_calib"] >> cam0Calib;
    std::string cam0Path = cameraPath(cam0Calib);
    CAM_NAMES.push_back(cam0Path);

    if(NUM_OF_CAM == 2)
    {
        STEREO = 1;
        std::string cam1Calib;
        fsSettings["cam1_calib"] >> cam1Calib;
        std::string cam1Path = cameraPath(cam1Calib);
        //printf("%s cam1 path\n", cam1Path.c_str() );
        CAM_NAMES.push_back(cam1Path);
        
        const cv::FileNode kalibrMatrix = fsSettings["T_cam_imu1"];
        if (!kalibrMatrix.empty() && !fsSettings["body_T_cam1"].empty())
            throw std::runtime_error("choose T_cam_imu1 or body_T_cam1, not both");
        const Eigen::Matrix4d T = hasKalibr ? readKalibrCamera(kalibr, 1).first :
            (!kalibrMatrix.empty() ? readExtrinsic(kalibrMatrix, "T_cam_imu1").inverse().eval() :
             readExtrinsic(fsSettings["body_T_cam1"], "body_T_cam1"));
        RIC.push_back(T.block<3, 3>(0, 0));
        TIC.push_back(T.block<3, 1>(0, 3));
        if (hasKalibr)
            ROS_INFO("Kalibr cam1 time shift %.9f s; VINS uses cam0 only", readKalibrCamera(kalibr, 1).second);
    }

    INIT_DEPTH = 5.0;
    BIAS_ACC_THRESHOLD = 0.1;
    BIAS_GYR_THRESHOLD = 0.1;

    if (!fsSettings["T_cam_imu0"].empty() && fsSettings["td"].empty())
        throw std::runtime_error("T_cam_imu0 requires an explicit cam0 td");
    TD = hasKalibr ? readKalibrCamera(kalibr, 0).second : static_cast<double>(fsSettings["td"]);
    if (!std::isfinite(TD))
        throw std::runtime_error("td must be finite");
    ESTIMATE_TD = fsSettings["estimate_td"];
    if (ESTIMATE_TD)
        ROS_INFO("Unsynchronized sensors, online estimate time offset, initial td: %f", TD);
    else
        ROS_INFO("Synchronized sensors, fix time offset: %f", TD);

    ROW = fsSettings["image_height"];
    COL = fsSettings["image_width"];
    if (ROW <= 0 || COL <= 0)
        throw std::runtime_error("image_width and image_height must be positive");
    ROS_INFO("ROW: %d COL: %d ", ROW, COL);

    if(!USE_IMU)
    {
        ESTIMATE_EXTRINSIC = 0;
        ESTIMATE_TD = 0;
        printf("no imu, fix extrinsic param; no time offset calibration\n");
    }

    VINS_RESULT_PATH = OUTPUT_FOLDER + "/vio.csv";
    std::cout << "result path " << VINS_RESULT_PATH << std::endl;
    std::ofstream fout(VINS_RESULT_PATH, std::ios::out);
    if (!fout)
        ROS_WARN("cannot write trajectory: %s", VINS_RESULT_PATH.c_str());

    fsSettings.release();
}
