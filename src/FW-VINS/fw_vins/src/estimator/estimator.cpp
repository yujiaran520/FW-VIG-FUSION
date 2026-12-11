/*******************************************************
 * Copyright (C) 2019, Aerial Robotics Group, Hong Kong University of Science and Technology
 * 
 * This file is part of VINS.
 * 
 * Licensed under the GNU General Public License v3.0;
 * you may not use this file except in compliance with the License.
 *******************************************************/

#include "estimator.h"
#include "backend_options.h"
#include "../utility/visualization.h"
#include <limits>
#include <iomanip>
#include <sstream>

namespace {
std::unique_ptr<ceres::LossFunction> makeLoss(const LossOptions &loss)
{
    switch (loss.type) {
    case LossType::None:   return nullptr;
    case LossType::Huber:  return std::make_unique<ceres::HuberLoss>(loss.scale);
    case LossType::Cauchy: return std::make_unique<ceres::CauchyLoss>(loss.scale);
    case LossType::SoftL1: return std::make_unique<ceres::SoftLOneLoss>(loss.scale);
    }
    throw std::logic_error("invalid backend loss type");
}
}

FwVinsEstimator::FwVinsEstimator(): f_manager{Rs}
{
    ROS_INFO("init begins");
    initThreadFlag = false;
    clearState();
}

FwVinsEstimator::~FwVinsEstimator()
{
    shutdown();
}

void FwVinsEstimator::shutdown()
{
    if (processThread.joinable())
    {
        processThread.join();
        printf("join thread \n");
    }
}

void FwVinsEstimator::clearState()
{
    mProcess.lock();
    std::lock_guard<std::mutex> propagationLock(mPropagate);
    if (diagnosticsFile.is_open() || structurelessDiagnostics.is_open() || initializationEvents.is_open())
        ++diagnosticsSegment;
    std::lock_guard<std::mutex> trackerLock(mTracker);
    {
        std::lock_guard<std::mutex> bufferLock(mBuf);
        while(!accBuf.empty())
            accBuf.pop();
        while(!gyrBuf.empty())
            gyrBuf.pop();
        while(!rawImuBuf.empty()) rawImuBuf.pop();
        imuLeft.reset(); flappingObserver.reset();lastMechanismTime=-1.;
        intervalEndpoints.clear(); previousEndpoint=flapping::Endpoint();
        while(!featureBuf.empty())
            featureBuf.pop();
    }

    prevTime = -1;
    curTime = 0;
    openExEstimation = 0;
    lastImageTime = 0.0;
    nextBackendImageTime = 0.0;
    hasLastImageTime = false;
    backendScheduleInitialized = false;
    imageSizeWarningIssued = false;
    inputImageSize = cv::Size();
    featureTracker.reset();
    initFirstPoseFlag = false;

    for (int i = 0; i < WINDOW_SIZE + 1; i++)
    {
        Rs[i].setIdentity();
        Ps[i].setZero();
        Vs[i].setZero();
        Bas[i].setZero();
        Bgs[i].setZero();
        flappingPreintegrations[i].reset();
        std::fill(para_Flapping[i],para_Flapping[i]+12,0.);
        dt_buf[i].clear();
        linear_acceleration_buf[i].clear();
        angular_velocity_buf[i].clear();

        delete pre_integrations[i];
        pre_integrations[i] = nullptr;
    }

    for (int i = 0; i < NUM_OF_CAM; i++)
    {
        tic[i] = Vector3d::Zero();
        ric[i] = Matrix3d::Identity();
    }

    first_imu = false;
    sum_of_back = 0;
    sum_of_front = 0;
    frame_count = 0;
    solver_flag = INITIAL;
    staticInitializer.reset();
    initial_timestamp = 0;
    for(auto &frame:all_image_frame) delete frame.second.pre_integration;
    all_image_frame.clear();

    delete tmp_pre_integration;
    delete last_marginalization_info;
    tmp_pre_integration = nullptr;
    last_marginalization_info = nullptr;
    last_marginalization_parameter_blocks.clear();
    flappingPriorSamples.clear();

    f_manager.clearState();

    failure_occur = 0;

    mProcess.unlock();
}

void FwVinsEstimator::setParameter()
{
    mProcess.lock();
    imuLoss = backend_options.loss_enabled ? makeLoss(backend_options.imu_loss) : nullptr;
    visualLoss = makeLoss(backend_options.loss_enabled ? backend_options.visual_loss : LossOptions{});
    for (int i = 0; i < NUM_OF_CAM; i++)
    {
        tic[i] = TIC[i];
        ric[i] = RIC[i];
        cout << " exitrinsic cam " << i << endl  << ric[i] << endl << tic[i].transpose() << endl;
    }
    f_manager.setRic(ric);
    ProjectionTwoFrameOneCamFactor::sqrt_info = FOCAL_LENGTH / 1.5 * Matrix2d::Identity();
    ProjectionTwoFrameTwoCamFactor::sqrt_info = FOCAL_LENGTH / 1.5 * Matrix2d::Identity();
    ProjectionOneFrameTwoCamFactor::sqrt_info = FOCAL_LENGTH / 1.5 * Matrix2d::Identity();
    td = TD;
    g = G;
    if (DEPTH_ADMISSION_DIAGNOSTICS && !depthAdmissionDiagnostics.is_open()) {
        depthAdmissionDiagnostics.open(OUTPUT_FOLDER + "/depth_admission.csv");
        if (!depthAdmissionDiagnostics) throw std::runtime_error("cannot open depth diagnostics");
        depthAdmissionDiagnostics << "image_time,tracked,long_tracks,active,attempts,admitted,fallback,low_angle,geometry_reject,mean_raw_px,mean_derotated_px,margin_old,outliers,speed,ba,bg,build_ms,marg_ms,initial_cost,final_cost,reproj_count,reproj_rms_px,svd_attempts,svd_depth_changes\n"
                                  << std::setprecision(17);
    }
    cout << "set g " << g.transpose() << endl;
    if (DIAGNOSTICS && !diagnosticsFile.is_open())
    {
        const std::string path = OUTPUT_FOLDER + "/intermediate.csv";
        diagnosticsFile.open(path, std::ios::out);
        if (!diagnosticsFile)
            throw std::runtime_error("cannot open diagnostics: " + path);
        diagnosticsFile << "segment,image_time,imu_time,imu_start,imu_samples,dt_min,dt_max,dt_sum,"
                           "preint_sum_dt,dp_x,dp_y,dp_z,dv_x,dv_y,dv_z,dq_w,dq_x,dq_y,dq_z,"
                           "cov_p_x,cov_v_x,cov_rot_x,ba_x,ba_y,ba_z,bg_x,bg_y,bg_z,"
                           "features,solver_state,td,noise_is_density\n";
        diagnosticsFile << std::setprecision(17);
    }
    // Record the same optimization timing/queue fields for both comparison branches.
    if(DIAGNOSTICS && !flappingDiagnostics.is_open()) {
        flappingDiagnostics.open(OUTPUT_FOLDER+"/flapping_diagnostics.csv");
        if(!flappingDiagnostics)throw std::runtime_error("cannot open flapping diagnostics");
        flappingDiagnostics<<"segment,image_time,frequency_hz,confidence,sample_period_s,preparation_ms,solver_ms,backend_ms,imu_backlog_s,feature_queue,explicit_samples,clipped_axes,coefficient_norm,solver_iterations,solver_usable,range_conflicts,flapping_enabled\n";
        flappingDiagnostics<<std::setprecision(17);
    }
    if(DIAGNOSTICS && !backendFrameDiagnostics.is_open()) {
        backendFrameDiagnostics.open(OUTPUT_FOLDER+"/backend_frame.csv");
        if(!backendFrameDiagnostics)throw std::runtime_error("cannot open backend frame diagnostics");
        backendFrameDiagnostics<<"segment,image_time,frame_ms,solver_state,accepted,imu_backlog_s,feature_queue,flapping_enabled\n";
        backendFrameDiagnostics<<std::setprecision(17);
    }
    {
        std::lock_guard<std::mutex> trackerLock(mTracker);
        featureTracker.readIntrinsicParameter(CAM_NAMES);
    }

    std::cout << "MULTIPLE_THREAD is " << MULTIPLE_THREAD << '\n';
    if (MULTIPLE_THREAD && !initThreadFlag)
    {
        initThreadFlag = true;
        processThread = std::thread(&FwVinsEstimator::processMeasurements, this);
    }
    mProcess.unlock();
}

void FwVinsEstimator::changeSensorType(int use_imu, int use_stereo)
{
    if ((backend_options.multiframe_svd.enabled && (use_stereo || !use_imu)) ||
        (!use_imu && backend_options.usesImuLoss())) {
        ROS_WARN("Sensor switch incompatible with enabled backend options");
        return;
    }
    if(structureless::options.enabled && (!use_imu || use_stereo)) {
        ROS_WARN("Structureless initialization requires mono+IMU; sensor switch rejected");
        return;
    }
    bool restart = false;
    mProcess.lock();
    if(!use_imu && !use_stereo)
        printf("at least use two sensors! \n");
    else
    {
        if(USE_IMU != use_imu)
        {
            USE_IMU = use_imu;
            if(USE_IMU)
            {
                // reuse imu; restart system
                restart = true;
            }
            else
            {
                if (last_marginalization_info != nullptr)
                    delete last_marginalization_info;

                tmp_pre_integration = nullptr;
                last_marginalization_info = nullptr;
                last_marginalization_parameter_blocks.clear();
            }
        }
        
        if (STEREO != use_stereo)
            restart = true;
        STEREO = use_stereo;
        printf("use imu %d use stereo %d\n", USE_IMU, STEREO);
    }
    mProcess.unlock();
    if(restart)
    {
        clearState();
        setParameter();
    }
}

void FwVinsEstimator::inputImage(double t, const cv::Mat &_img, const cv::Mat &_img1)
{
    std::unique_lock<std::mutex> trackerLock(mTracker);
    if (!std::isfinite(t) || (hasLastImageTime && t <= lastImageTime))
    {
        ROS_WARN("drop image with non-increasing timestamp: %.9f after %.9f", t, lastImageTime);
        return;
    }
    if (_img.empty() || (STEREO && _img1.empty()))
    {
        ROS_WARN("drop incomplete image frame");
        return;
    }
    if (!_img1.empty() && _img1.size() != _img.size())
    {
        ROS_WARN("drop stereo frame with different left/right image sizes");
        return;
    }
    if (!inputImageSize.empty() && _img.size() != inputImageSize)
    {
        ROS_WARN("drop image after unexpected resolution change");
        return;
    }
    if (inputImageSize.empty())
        inputImageSize = _img.size();
    if (!imageSizeWarningIssued && (_img.cols != COL || _img.rows != ROW))
    {
        ROS_WARN("received image size does not match image_width/image_height");
        imageSizeWarningIssued = true;
    }
    lastImageTime = t;
    hasLastImageTime = true;

    map<int, vector<pair<int, Eigen::Matrix<double, 7, 1>>>> featureFrame;
    TicToc featureTrackerTime;

    if(_img1.empty())
        featureFrame = featureTracker.trackImage(t, _img);
    else
        featureFrame = featureTracker.trackImage(t, _img, _img1);
    //printf("featureTracker time: %f\n", featureTrackerTime.toc());

    if (SHOW_TRACK)
    {
        cv::Mat imgTrack = featureTracker.getTrackImage();
        pubTrackImage(imgTrack, t);
    }
    
    const bool publishToBackend = FREQ <= 0.0 || !backendScheduleInitialized ||
                                  t >= nextBackendImageTime - 1e-6;
    if (!publishToBackend)
        return;
    if (FREQ > 0.0)
    {
        if (!backendScheduleInitialized)
        {
            nextBackendImageTime = t;
            backendScheduleInitialized = true;
        }
        const double period = 1.0 / FREQ;
        const double periodsToAdvance = std::floor(std::max(0.0, t - nextBackendImageTime) / period) + 1.0;
        nextBackendImageTime += periodsToAdvance * period;
        if (nextBackendImageTime <= t)
            nextBackendImageTime = std::nextafter(t, std::numeric_limits<double>::infinity());
    }
    {
        std::lock_guard<std::mutex> bufferLock(mBuf);
        featureBuf.push(make_pair(t, featureFrame));
    }
    trackerLock.unlock();

    if(!MULTIPLE_THREAD)
    {
        TicToc processTime;
        processMeasurements();
        printf("process time: %f\n", processTime.toc());
    }
    
}

void FwVinsEstimator::inputIMU(double t, const Vector3d &linearAcceleration, const Vector3d &angularVelocity)
{
    mBuf.lock();
    flapping::V6 y,n; y<<linearAcceleration,angularVelocity; n<<ACC_N,GYR_N;
    auto raw=flappingObserver.observe(t,y,n,IMU_NOISE_IS_DENSITY);
    if(!raw) {mBuf.unlock();return;} // duplicate, reversed, or nonfinite timestamp/value
    rawImuBuf.push(raw);
    accBuf.push(make_pair(t, linearAcceleration));
    gyrBuf.push(make_pair(t, angularVelocity));
    //printf("input imu with time %f \n", t);
    mBuf.unlock();

    if (solver_flag == NON_LINEAR)
    {
        mPropagate.lock();
        if(solver_flag == NON_LINEAR) {
            fastPredictIMU(t, linearAcceleration, angularVelocity);
            pubLatestOdometry(latest_P, latest_Q, latest_V, t);
        }
        mPropagate.unlock();
    }
}

void FwVinsEstimator::inputFeature(double t, const map<int, vector<pair<int, Eigen::Matrix<double, 7, 1>>>> &featureFrame)
{
    ROS_ERROR("deprecated at VINS-Fusion");
    assert(0);
    mBuf.lock();
    featureBuf.push(make_pair(t, featureFrame));
    mBuf.unlock();

    if(!MULTIPLE_THREAD)
        processMeasurements();
}


bool FwVinsEstimator::getIMUInterval(double t0, double t1, vector<pair<double, Eigen::Vector3d>> &accVector, 
                                vector<pair<double, Eigen::Vector3d>> &gyrVector)
{
    using namespace flapping;
    intervalEndpoints.clear();
    if(rawImuBuf.empty() || t1>rawImuBuf.back()->time || (t0>=0. && t1<=t0))return false;
    if(t0<0.)t0=rawImuBuf.front()->time;
    if(t1<t0)return false;
    auto pop=[&](){imuLeft=rawImuBuf.front();rawImuBuf.pop();accBuf.pop();gyrBuf.pop();};
    while(!rawImuBuf.empty() && rawImuBuf.front()->time<=t0)pop();
    Endpoint start;
    if(imuLeft && imuLeft->time==t0) {imuLeft->boundary=true;start=endpoint(imuLeft);}
    else if(imuLeft && !rawImuBuf.empty())start=interpolate(imuLeft,rawImuBuf.front(),t0);
    else return false; // image precedes the first IMU: no invented initial measurement
    intervalEndpoints.push_back(start);
    while(!rawImuBuf.empty() && rawImuBuf.front()->time<t1) {
        intervalEndpoints.push_back(endpoint(rawImuBuf.front()));pop();
    }
    if(t1>t0) {
        if(rawImuBuf.empty())return false;
        if(rawImuBuf.front()->time==t1) {rawImuBuf.front()->boundary=true;intervalEndpoints.push_back(endpoint(rawImuBuf.front()));}
        else intervalEndpoints.push_back(interpolate(imuLeft,rawImuBuf.front(),t1));
    }
    if(flapping::options.enabled)flappingObserver.update();
    intervalProfile=flappingObserver.profile();
    for(const auto&e:intervalEndpoints) {const V6 y=e.measured();accVector.emplace_back(e.time,y.head<3>());gyrVector.emplace_back(e.time,y.tail<3>());}
    return true;
}

bool FwVinsEstimator::IMUAvailable(double t)
{
    if(!accBuf.empty() && t <= accBuf.back().first)
        return true;
    else
        return false;
}

void FwVinsEstimator::processMeasurements()
{
    while (rclcpp::ok())
    {
        // cout << "[processMeasurements]  loop - start" << endl;

        mProcess.lock();
        pair<double, map<int, vector<pair<int, Eigen::Matrix<double, 7, 1> > > > > feature;
        vector<pair<double, Eigen::Vector3d>> accVector, gyrVector;
        mBuf.lock();
        const bool hasFeature = !featureBuf.empty();
        if (hasFeature)
            feature = featureBuf.front();
        mBuf.unlock();
        if(hasFeature)
        {
            // cout << "1" << endl;
            curTime = feature.first + td;
            // std::cout << "t0: " << std::fixed << curTime << std::endl;
            while(rclcpp::ok())
            {
                mBuf.lock();
                const bool measurementsAvailable = !USE_IMU || IMUAvailable(feature.first + td);
                mBuf.unlock();
                if (measurementsAvailable)
                    break;
                else
                {
                    printf("wait for imu ... \n");
                    if (! MULTIPLE_THREAD)
                    {
                        mProcess.unlock();
                        return;
                    }
                    std::chrono::milliseconds dura(5);
                    std::this_thread::sleep_for(dura);
                }
            }
            if (!rclcpp::ok())
            {
                mProcess.unlock();
                return;
            }
            // Excludes IMU availability waiting; includes extraction, propagation,
            // initialization/optimization/marginalization and result publication.
            const auto frameStart=std::chrono::steady_clock::now();
            const double frameImuTime=curTime;
            mBuf.lock();
            if(USE_IMU)
            {
                // cout << "2-1)" << endl;
                if(!getIMUInterval(prevTime, curTime, accVector, gyrVector)) {
                    featureBuf.pop(); mBuf.unlock(); mProcess.unlock();
                    if(!MULTIPLE_THREAD)return;
                    continue;
                }
                // cout << "2-2)" << endl;
            }

            featureBuf.pop();
            mBuf.unlock();
            auto writeBackendFrame=[&](bool accepted){if(backendFrameDiagnostics.is_open()) {
                const double ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-frameStart).count();
                double backlog=0.;size_t queued=0;
                {std::lock_guard<std::mutex>lock(mBuf);if(!accBuf.empty())backlog=std::max(0.,accBuf.back().first-frameImuTime);queued=featureBuf.size();}
                backendFrameDiagnostics<<diagnosticsSegment<<','<<feature.first<<','<<ms<<','<<(solver_flag==NON_LINEAR)<<','<<accepted<<','<<backlog<<','<<queued<<','<<flapping::options.enabled<<'\n';
                backendFrameDiagnostics.flush();
            }};

            // cout << "3" << endl;
            if(USE_IMU)
            {
                if(!initFirstPoseFlag)
                    initFirstIMUPose(accVector);
                for(size_t i = 0; i < accVector.size(); i++)
                {
                    const double dt=i==0 ? 0. : accVector[i].first-accVector[i-1].first;
                    activeEndpoint=intervalEndpoints[i];
                    processIMU(accVector[i].first, dt, accVector[i].second, gyrVector[i].second);
                }
            }
            // cout << "4" << endl;

            std::ostringstream diagnostic;
            if (diagnosticsFile.is_open())
            {
                double dtMin = std::numeric_limits<double>::infinity();
                double dtMax = 0.0, dtSum = 0.0;
                for (size_t i = 0; i < accVector.size(); ++i)
                {
                    if (i == 0 && prevTime < 0.0)
                        continue;
                    const double dt = i == 0 ? accVector[i].first - prevTime :
                        (i + 1 == accVector.size() ? curTime - accVector[i - 1].first :
                         accVector[i].first - accVector[i - 1].first);
                    if (std::isfinite(dt) && dt > 0.0)
                    {
                        dtMin = std::min(dtMin, dt);
                        dtMax = std::max(dtMax, dt);
                        dtSum += dt;
                    }
                }
                const IntegrationBase *pre = frame_count > 0 ? pre_integrations[frame_count] : nullptr;
                diagnostic << std::setprecision(17) << diagnosticsSegment << ',' << feature.first << ',' << curTime << ','
                           << prevTime << ',' << accVector.size() << ',' << (std::isfinite(dtMin) ? dtMin : 0.0)
                           << ',' << dtMax << ',' << dtSum << ',' << (pre ? pre->sum_dt : 0.0);
                const Vector3d dp = pre ? pre->delta_p : Vector3d::Zero().eval();
                const Vector3d dv = pre ? pre->delta_v : Vector3d::Zero().eval();
                const Quaterniond dq = pre ? pre->delta_q : Quaterniond::Identity();
                diagnostic << ',' << dp.x() << ',' << dp.y() << ',' << dp.z()
                           << ',' << dv.x() << ',' << dv.y() << ',' << dv.z()
                           << ',' << dq.w() << ',' << dq.x() << ',' << dq.y() << ',' << dq.z()
                           << ',' << (pre ? pre->covariance(0, 0) : 0.0)
                           << ',' << (pre ? pre->covariance(6, 6) : 0.0)
                           << ',' << (pre ? pre->covariance(3, 3) : 0.0);
            }
            if (!processImage(feature.second, feature.first))
            {
                writeBackendFrame(false);
                mProcess.unlock();
                continue;
            }
            prevTime = curTime;
            if (diagnosticsFile.is_open())
            {
                diagnostic << ',' << Bas[frame_count].x() << ',' << Bas[frame_count].y()
                           << ',' << Bas[frame_count].z() << ',' << Bgs[frame_count].x()
                           << ',' << Bgs[frame_count].y() << ',' << Bgs[frame_count].z()
                           << ',' << feature.second.size() << ',' << (solver_flag == NON_LINEAR ? 1 : 0)
                           << ',' << td << ',' << IMU_NOISE_IS_DENSITY << '\n';
                diagnosticsFile << diagnostic.str();
            }

            // cout << "5" << endl;

            printStatistics(*this, 0);

            std_msgs::msg::Header header;
            header.frame_id = "world";

            int sec_ts = (int)feature.first;
            uint nsec_ts = (uint)((feature.first - sec_ts) * 1e9);
            header.stamp.sec = sec_ts;
            header.stamp.nanosec = nsec_ts;

            pubOdometry(*this, header);
            // cout << "5-1" << endl;
            pubKeyPoses(*this, header);
            // cout << "5-2" << endl;
            pubCameraPose(*this, header);
            // cout << "5-3" << endl;
            pubPointCloud(*this, header);
            // cout << "5-4" << endl;
            pubKeyframe(*this);
            // cout << "5-5" << endl;
            pubTF(*this, header);
            writeBackendFrame(true);
            // cout << "5-6" << endl;
            // cout << "6" << endl;

            // assert(0);
        }
        mProcess.unlock();
        // cout << "[processMeasurements]  loop - end" << endl;

        if (! MULTIPLE_THREAD)
            break;

        std::chrono::milliseconds dura(2);
        std::this_thread::sleep_for(dura);
    }
}


void FwVinsEstimator::initFirstIMUPose(vector<pair<double, Eigen::Vector3d>> &accVector)
{
    printf("init first imu pose\n");
    initFirstPoseFlag = true;
    //return;
    Eigen::Vector3d averAcc(0, 0, 0);
    int n = (int)accVector.size();
    for(size_t i = 0; i < accVector.size(); i++)
    {
        averAcc = averAcc + accVector[i].second;
    }
    averAcc = averAcc / n;
    printf("averge acc %f %f %f\n", averAcc.x(), averAcc.y(), averAcc.z());
    Matrix3d R0 = Utility::g2R(averAcc);
    double yaw = Utility::R2ypr(R0).x();
    R0 = Utility::ypr2R(Eigen::Vector3d{-yaw, 0, 0}) * R0;
    Rs[0] = R0;
    cout << "init R0 " << endl << Rs[0] << endl;
    //Vs[0] = Vector3d(5, 0, 0);
}

void FwVinsEstimator::processIMU(double t, double dt, const Vector3d &linear_acceleration, const Vector3d &angular_velocity)
{
    if (!first_imu)
    {
        first_imu = true;
        acc_0 = linear_acceleration;
        gyr_0 = angular_velocity;
    }
    if(dt<=0.) {
        acc_0=linear_acceleration;gyr_0=angular_velocity;previousEndpoint=activeEndpoint;
        if(!pre_integrations[frame_count])pre_integrations[frame_count]=new IntegrationBase{acc_0,gyr_0,Bas[frame_count],Bgs[frame_count]};
        return;
    }

    if (!pre_integrations[frame_count])
    {
        pre_integrations[frame_count] = new IntegrationBase{acc_0, gyr_0, Bas[frame_count], Bgs[frame_count]};
    }
    if (frame_count != 0)
    {
        if(flapping::options.enabled) {
            if(!flappingPreintegrations[frame_count])flappingPreintegrations[frame_count]=std::make_shared<flapping::Preintegration>(previousEndpoint,intervalProfile,Bas[frame_count-1],Bgs[frame_count-1],Eigen::Map<const flapping::V12>(para_Flapping[frame_count-1]));
            flappingPreintegrations[frame_count]->append(activeEndpoint);
        }
        pre_integrations[frame_count]->push_back(dt, linear_acceleration, angular_velocity);
        //if(solver_flag != NON_LINEAR)
            tmp_pre_integration->push_back(dt, linear_acceleration, angular_velocity);

        dt_buf[frame_count].push_back(dt);
        linear_acceleration_buf[frame_count].push_back(linear_acceleration);
        angular_velocity_buf[frame_count].push_back(angular_velocity);

        int j = frame_count;         
        Vector3d f0=acc_0-Bas[j],f1=linear_acceleration-Bas[j];
        Vector3d w0=gyr_0-Bgs[j],w1=angular_velocity-Bgs[j];
        if(flapping::options.enabled) {
            const auto pre=flappingPreintegrations[frame_count];
            const auto z=Eigen::Map<const flapping::V12>(para_Flapping[frame_count-1]);
            const flapping::V6 u0=pre->input(previousEndpoint,z),u1=pre->input(activeEndpoint,z);
            f0=u0.head<3>();f1=u1.head<3>();w0=u0.tail<3>();w1=u1.tail<3>();
        }
        Vector3d un_acc_0 = Rs[j] * f0 - g;
        Vector3d un_gyr = 0.5 * (w0+w1);
        Rs[j] *= flapping::exp(un_gyr * dt).toRotationMatrix();
        Vector3d un_acc_1 = Rs[j] * f1 - g;
        Vector3d un_acc = 0.5 * (un_acc_0 + un_acc_1);
        Ps[j] += dt * Vs[j] + 0.5 * dt * dt * un_acc;
        Vs[j] += dt * un_acc;
    }
    acc_0 = linear_acceleration;
    gyr_0 = angular_velocity; 
    previousEndpoint=activeEndpoint;
}

bool FwVinsEstimator::processImage(const map<int, vector<pair<int, Eigen::Matrix<double, 7, 1>>>> &image, const double header)
{
    if(flapping::options.enabled && frame_count>0 && flappingPreintegrations[frame_count]) {
        Eigen::Map<flapping::V12> current(para_Flapping[frame_count]);
        current=flapping::coefficientTransition(flappingPreintegrations[frame_count]->profile.frequency,flappingPreintegrations[frame_count]->duration())*Eigen::Map<const flapping::V12>(para_Flapping[frame_count-1]);
    }


    cout << std::fixed << header << endl;

    ROS_DEBUG("new image coming ------------------------------------------");
    ROS_DEBUG("Adding feature points %lu", image.size());
    if (f_manager.addFeatureCheckParallax(frame_count, image, td))
    {
        marginalization_flag = MARGIN_OLD;
        //printf("keyframe\n");
    }
    else
    {
        marginalization_flag = MARGIN_SECOND_NEW;
        //printf("non-keyframe\n");
    }

    // Bounded one-image intervals: avoid deleting an intermediate coefficient state
    // and then re-adding its measurements through a merged interval.
    if((flapping::options.enabled || ABLATION_FORCE_OLDEST) && USE_IMU)marginalization_flag=MARGIN_OLD;
    ROS_DEBUG("%s", marginalization_flag ? "Non-keyframe" : "Keyframe");
    ROS_DEBUG("Solving %d", frame_count);
    ROS_DEBUG("number of feature: %d", f_manager.getFeatureCount());
    Headers[frame_count] = header;

    ImageFrame imageframe(image, header);
    imageframe.pre_integration = tmp_pre_integration;
    if (solver_flag == INITIAL && USE_IMU && !STEREO &&
        structureless::options.enabled && structureless::options.static_fallback) {
        structureless::StaticInitializer::Features features;
        for (const auto &entry : image) {
            for (const auto &observation : entry.second) {
                if (observation.first == 0) {
                    const Vector2d pixel = observation.second.segment<2>(3);
                    if (pixel.allFinite())
                        features.emplace(entry.first, pixel);
                    break;
                }
            }
        }
        staticInitializer.addFrame(header, std::move(features), tmp_pre_integration, structureless::options);
    }
    all_image_frame.insert(make_pair(header, imageframe));
    tmp_pre_integration = new IntegrationBase{acc_0, gyr_0, Bas[frame_count], Bgs[frame_count]};

    if(ESTIMATE_EXTRINSIC == 2)
    {
        ROS_INFO("calibrating extrinsic param, rotation movement is needed");
        if (frame_count != 0)
        {
            vector<pair<Vector3d, Vector3d>> corres = f_manager.getCorresponding(frame_count - 1, frame_count);
            Matrix3d calib_ric;
            if (initial_ex_rotation.CalibrationExRotation(corres, pre_integrations[frame_count]->delta_q, calib_ric))
            {
                ROS_WARN("initial extrinsic rotation calib success");
                // ROS_WARN_STREAM("initial extrinsic rotation: " << endl << calib_ric);
                ric[0] = calib_ric;
                RIC[0] = calib_ric;
                ESTIMATE_EXTRINSIC = 1;
            }
        }
    }


    if (solver_flag == INITIAL)
    {
        // Research goal 1: monocular metric initialization before the Ceres
        // sliding window. Failed structureless attempts advance the window.
        if (!STEREO && USE_IMU)
        {
            if (frame_count == WINDOW_SIZE)
            {
                bool result = false;
                if(ESTIMATE_EXTRINSIC != 2 && (header - initial_timestamp) > 0.1)
                {
                    ++initializationAttempt;
                    initializationReason="unclassified";
                    TicToc initializer_timer;
                    result = structureless::options.enabled ? initializeMonocularInertial() : initialStructure();
                    const double initializer_ms=initializer_timer.toc();
                    writeInitializationEvent("initializer",result,initializer_ms);
                    initial_timestamp = header;   
                }
                if(result)
                {
                    TicToc handoff_timer;
                    optimization();
                    updateLatestStates();
                    solver_flag = NON_LINEAR;
                    staticInitializer.reset();
                    writeInitializationEvent("handoff",true,handoff_timer.toc());
                    slideWindow();
                    ROS_INFO("Initialization finish!");
                }
                else
                    slideWindow();
            }
        }

        // stereo + IMU initilization
        if(STEREO && USE_IMU)
        {
            f_manager.initFramePoseByPnP(frame_count, Ps, Rs, tic, ric);
            f_manager.triangulate(frame_count, Ps, Rs, tic, ric);
            if (frame_count == WINDOW_SIZE)
            {
                map<double, ImageFrame>::iterator frame_it;
                int i = 0;
                for (frame_it = all_image_frame.begin(); frame_it != all_image_frame.end(); frame_it++)
                {
                    frame_it->second.R = Rs[i];
                    frame_it->second.T = Ps[i];
                    i++;
                }
                solveGyroscopeBias(all_image_frame, Bgs);
                for (int i = 0; i <= WINDOW_SIZE; i++)
                {
                    pre_integrations[i]->repropagate(Vector3d::Zero(), Bgs[i]);
                }
                optimization();
                updateLatestStates();
                solver_flag = NON_LINEAR;
                slideWindow();
                ROS_INFO("Initialization finish!");
            }
        }

        // stereo only initilization
        if(STEREO && !USE_IMU)
        {
            f_manager.initFramePoseByPnP(frame_count, Ps, Rs, tic, ric);
            f_manager.triangulate(frame_count, Ps, Rs, tic, ric);
            optimization();

            if(frame_count == WINDOW_SIZE)
            {
                optimization();
                updateLatestStates();
                solver_flag = NON_LINEAR;
                slideWindow();
                ROS_INFO("Initialization finish!");
            }
        }

        if(frame_count < WINDOW_SIZE)
        {
            frame_count++;
            int prev_frame = frame_count - 1;
            Ps[frame_count] = Ps[prev_frame];
            Vs[frame_count] = Vs[prev_frame];
            Rs[frame_count] = Rs[prev_frame];
            Bas[frame_count] = Bas[prev_frame];
            Bgs[frame_count] = Bgs[prev_frame];
            Eigen::Map<flapping::V12> next(para_Flapping[frame_count]);
            next=Eigen::Map<const flapping::V12>(para_Flapping[prev_frame]);
        }

    }
    else
    {
        if(!USE_IMU)
            f_manager.initFramePoseByPnP(frame_count, Ps, Rs, tic, ric);
        if(DELAYED_DEPTH_ADMISSION) f_manager.beginDelayedDepth();
        // The optional multi-frame SVD changes depth seeds, not admission to BA.
        f_manager.triangulate(frame_count, Ps, Rs, tic, ric, backend_options.multiframe_svd.enabled);

        // optimization
        TicToc t_solve;
        optimization();
        ROS_INFO("solver costs: %f [ms]", t_solve.toc());

        set<int> removeIndex;
        outliersRejection(removeIndex);
        if (depthAdmissionDiagnostics.is_open()) {
            const auto &d = f_manager.depthStats;
            depthAdmissionDiagnostics << header << ',' << f_manager.feature.size() << ',' << f_manager.long_track_num
                << ',' << f_manager.getFeatureCount() << ',' << d.attempts << ',' << d.admitted << ',' << d.fallback
                << ',' << d.low_angle << ',' << d.geometry << ',' << (d.attempts ? d.raw_sum/d.attempts : NAN)
                << ',' << (d.attempts ? d.angle_sum/d.attempts : NAN) << ',' << (marginalization_flag==MARGIN_OLD)
                << ',' << removeIndex.size() << ',' << Vs[frame_count].norm() << ',' << Bas[frame_count].norm()
                << ',' << Bgs[frame_count].norm() << ',' << depthBuildMs << ',' << depthMargMs
                << ',' << depthInitialCost << ',' << depthFinalCost << ',' << depthReprojCount << ','
                << (depthReprojCount ? FOCAL_LENGTH*std::sqrt(depthReprojSsq/depthReprojCount) : NAN)
                << ',' << d.svd_attempts << ',' << d.svd_depth_changes << '\n';
        }
        f_manager.removeOutlier(removeIndex);
        if (! MULTIPLE_THREAD)
        {
            {
                std::lock_guard<std::mutex> trackerLock(mTracker);
                featureTracker.removeOutliers(removeIndex);
            }
            predictPtsInNextFrame();
        }
            

        if (failureDetection())
        {
            ROS_WARN("failure detection!");
            failure_occur = 1;
            clearState();
            setParameter();
            ROS_WARN("system reboot!");
            return false;
        }

        slideWindow();
        f_manager.removeFailures();
        // prepare output of VINS
        key_poses.clear();
        for (int i = 0; i <= WINDOW_SIZE; i++)
            key_poses.push_back(Ps[i]);

        last_R = Rs[WINDOW_SIZE];
        last_P = Ps[WINDOW_SIZE];
        last_R0 = Rs[0];
        last_P0 = Ps[0];
        updateLatestStates();
    }
    return true;
}

bool FwVinsEstimator::initialStructure()
{
    TicToc t_sfm;
    //check imu observibility
    {
        map<double, ImageFrame>::iterator frame_it;
        Vector3d sum_g;
        for (frame_it = all_image_frame.begin(), frame_it++; frame_it != all_image_frame.end(); frame_it++)
        {
            double dt = frame_it->second.pre_integration->sum_dt;
            Vector3d tmp_g = frame_it->second.pre_integration->delta_v / dt;
            sum_g += tmp_g;
        }
        Vector3d aver_g;
        aver_g = sum_g * 1.0 / ((int)all_image_frame.size() - 1);
        double var = 0;
        for (frame_it = all_image_frame.begin(), frame_it++; frame_it != all_image_frame.end(); frame_it++)
        {
            double dt = frame_it->second.pre_integration->sum_dt;
            Vector3d tmp_g = frame_it->second.pre_integration->delta_v / dt;
            var += (tmp_g - aver_g).transpose() * (tmp_g - aver_g);
            //cout << "frame g " << tmp_g.transpose() << endl;
        }
        var = sqrt(var / ((int)all_image_frame.size() - 1));
        //ROS_WARN("IMU variation %f!", var);
        if(var < 0.25)
        {
            ROS_INFO("IMU excitation not enouth!");
            //return false;
        }
    }
    // global sfm
    Quaterniond Q[frame_count + 1];
    Vector3d T[frame_count + 1];
    map<int, Vector3d> sfm_tracked_points;
    vector<SFMFeature> sfm_f;
    for (auto &it_per_id : f_manager.feature)
    {
        int imu_j = it_per_id.start_frame - 1;
        SFMFeature tmp_feature;
        tmp_feature.state = false;
        tmp_feature.id = it_per_id.feature_id;
        for (auto &it_per_frame : it_per_id.feature_per_frame)
        {
            imu_j++;
            Vector3d pts_j = it_per_frame.point;
            tmp_feature.observation.push_back(make_pair(imu_j, Eigen::Vector2d{pts_j.x(), pts_j.y()}));
        }
        sfm_f.push_back(tmp_feature);
    } 
    Matrix3d relative_R;
    Vector3d relative_T;
    int l;
    if (!relativePose(relative_R, relative_T, l))
    {
        initializationReason="sfm_features_or_parallax";
        ROS_INFO("Not enough features or parallax; Move device around");
        return false;
    }
    GlobalSFM sfm;
    if(!sfm.construct(frame_count + 1, Q, T, l,
              relative_R, relative_T,
              sfm_f, sfm_tracked_points))
    {
        ROS_DEBUG("global SFM failed!");
        initializationReason="sfm_construction";
        marginalization_flag = MARGIN_OLD;
        return false;
    }

    //solve pnp for all frame
    map<double, ImageFrame>::iterator frame_it;
    map<int, Vector3d>::iterator it;
    frame_it = all_image_frame.begin( );
    for (int i = 0; frame_it != all_image_frame.end( ); frame_it++)
    {
        // provide initial guess
        cv::Mat r, rvec, t, D, tmp_r;
        if((frame_it->first) == Headers[i])
        {
            frame_it->second.is_key_frame = true;
            frame_it->second.R = Q[i].toRotationMatrix() * RIC[0].transpose();
            frame_it->second.T = T[i];
            i++;
            continue;
        }
        if((frame_it->first) > Headers[i])
        {
            i++;
        }
        Matrix3d R_inital = (Q[i].inverse()).toRotationMatrix();
        Vector3d P_inital = - R_inital * T[i];
        cv::eigen2cv(R_inital, tmp_r);
        cv::Rodrigues(tmp_r, rvec);
        cv::eigen2cv(P_inital, t);

        frame_it->second.is_key_frame = false;
        vector<cv::Point3f> pts_3_vector;
        vector<cv::Point2f> pts_2_vector;
        for (auto &id_pts : frame_it->second.points)
        {
            int feature_id = id_pts.first;
            for (auto &i_p : id_pts.second)
            {
                it = sfm_tracked_points.find(feature_id);
                if(it != sfm_tracked_points.end())
                {
                    Vector3d world_pts = it->second;
                    cv::Point3f pts_3(world_pts(0), world_pts(1), world_pts(2));
                    pts_3_vector.push_back(pts_3);
                    Vector2d img_pts = i_p.second.head<2>();
                    cv::Point2f pts_2(img_pts(0), img_pts(1));
                    pts_2_vector.push_back(pts_2);
                }
            }
        }
        cv::Mat K = (cv::Mat_<double>(3, 3) << 1, 0, 0, 0, 1, 0, 0, 0, 1);     
        if(pts_3_vector.size() < 6)
        {
            initializationReason="sfm_pnp_points";
            cout << "pts_3_vector size " << pts_3_vector.size() << endl;
            ROS_DEBUG("Not enough points for solve pnp !");
            return false;
        }
        if (! cv::solvePnP(pts_3_vector, pts_2_vector, K, D, rvec, t, 1))
        {
            initializationReason="sfm_pnp_solve";
            ROS_DEBUG("solve pnp fail!");
            return false;
        }
        cv::Rodrigues(rvec, r);
        MatrixXd R_pnp,tmp_R_pnp;
        cv::cv2eigen(r, tmp_R_pnp);
        R_pnp = tmp_R_pnp.transpose();
        MatrixXd T_pnp;
        cv::cv2eigen(t, T_pnp);
        T_pnp = R_pnp * (-T_pnp);
        frame_it->second.R = R_pnp * RIC[0].transpose();
        frame_it->second.T = T_pnp;
    }
    if (visualInitialAlign()) {
        initializationReason="accepted";
        return true;
    }
    else
    {
        ROS_INFO("misalign visual structure with IMU");
        initializationReason="visual_imu_alignment";
        return false;
    }

}

bool FwVinsEstimator::visualInitialAlign()
{
    TicToc t_g;
    VectorXd x;
    //solve scale
    bool result = VisualIMUAlignment(all_image_frame, Bgs, g, x);
    if(!result)
    {
        ROS_DEBUG("solve g failed!");
        return false;
    }

    // change state
    for (int i = 0; i <= frame_count; i++)
    {
        Matrix3d Ri = all_image_frame[Headers[i]].R;
        Vector3d Pi = all_image_frame[Headers[i]].T;
        Ps[i] = Pi;
        Rs[i] = Ri;
        all_image_frame[Headers[i]].is_key_frame = true;
    }

    double s = (x.tail<1>())(0);
    for (int i = 0; i <= WINDOW_SIZE; i++)
    {
        pre_integrations[i]->repropagate(Vector3d::Zero(), Bgs[i]);
    }
    for (int i = frame_count; i >= 0; i--)
        Ps[i] = s * Ps[i] - Rs[i] * TIC[0] - (s * Ps[0] - Rs[0] * TIC[0]);
    int kv = -1;
    map<double, ImageFrame>::iterator frame_i;
    for (frame_i = all_image_frame.begin(); frame_i != all_image_frame.end(); frame_i++)
    {
        if(frame_i->second.is_key_frame)
        {
            kv++;
            Vs[kv] = frame_i->second.R * x.segment<3>(kv * 3);
        }
    }

    Matrix3d R0 = Utility::g2R(g);
    double yaw = Utility::R2ypr(R0 * Rs[0]).x();
    R0 = Utility::ypr2R(Eigen::Vector3d{-yaw, 0, 0}) * R0;
    g = R0 * g;
    //Matrix3d rot_diff = R0 * Rs[0].transpose();
    Matrix3d rot_diff = R0;
    for (int i = 0; i <= frame_count; i++)
    {
        Ps[i] = rot_diff * Ps[i];
        Rs[i] = rot_diff * Rs[i];
        Vs[i] = rot_diff * Vs[i];
    }
    // ROS_DEBUG_STREAM("g0     " << g.transpose());
    // ROS_DEBUG_STREAM("my R0  " << Utility::R2ypr(Rs[0]).transpose()); 

    f_manager.clearDepth();
    f_manager.triangulate(frame_count, Ps, Rs, tic, ric);

    return true;
}

bool FwVinsEstimator::relativePose(Matrix3d &relative_R, Vector3d &relative_T, int &l)
{
    // find previous frame which contians enough correspondance and parallex with newest frame
    for (int i = 0; i < WINDOW_SIZE; i++)
    {
        vector<pair<Vector3d, Vector3d>> corres;
        corres = f_manager.getCorresponding(i, WINDOW_SIZE);
        if (corres.size() > 20)
        {
            double sum_parallax = 0;
            double average_parallax;
            for (int j = 0; j < int(corres.size()); j++)
            {
                Vector2d pts_0(corres[j].first(0), corres[j].first(1));
                Vector2d pts_1(corres[j].second(0), corres[j].second(1));
                double parallax = (pts_0 - pts_1).norm();
                sum_parallax = sum_parallax + parallax;

            }
            average_parallax = 1.0 * sum_parallax / int(corres.size());
            if(average_parallax * 460 > 30 && m_estimator.solveRelativeRT(corres, relative_R, relative_T))
            {
                l = i;
                ROS_DEBUG("average_parallax %f choose l %d and newest frame to triangulate the whole structure", average_parallax * 460, l);
                return true;
            }
        }
    }
    return false;
}

void FwVinsEstimator::vector2double()
{
    for (int i = 0; i <= WINDOW_SIZE; i++)
    {
        // cout << Ps[i].x() << " " << Ps[i].y() << " " << Ps[i].z() << endl;
        // cout << "--------" << endl;

        para_Pose[i][0] = Ps[i].x();
        para_Pose[i][1] = Ps[i].y();
        para_Pose[i][2] = Ps[i].z();
        Quaterniond q{Rs[i]};
        para_Pose[i][3] = q.x();
        para_Pose[i][4] = q.y();
        para_Pose[i][5] = q.z();
        para_Pose[i][6] = q.w();

        if(USE_IMU)
        {
            para_SpeedBias[i][0] = Vs[i].x();
            para_SpeedBias[i][1] = Vs[i].y();
            para_SpeedBias[i][2] = Vs[i].z();

            para_SpeedBias[i][3] = Bas[i].x();
            para_SpeedBias[i][4] = Bas[i].y();
            para_SpeedBias[i][5] = Bas[i].z();

            para_SpeedBias[i][6] = Bgs[i].x();
            para_SpeedBias[i][7] = Bgs[i].y();
            para_SpeedBias[i][8] = Bgs[i].z();
        }
    }

    for (int i = 0; i < NUM_OF_CAM; i++)
    {
        para_Ex_Pose[i][0] = tic[i].x();
        para_Ex_Pose[i][1] = tic[i].y();
        para_Ex_Pose[i][2] = tic[i].z();
        Quaterniond q{ric[i]};
        para_Ex_Pose[i][3] = q.x();
        para_Ex_Pose[i][4] = q.y();
        para_Ex_Pose[i][5] = q.z();
        para_Ex_Pose[i][6] = q.w();
    }


    VectorXd dep = f_manager.getDepthVector();
    for (int i = 0; i < f_manager.getFeatureCount(); i++)
        para_Feature[i][0] = dep(i);

    para_Td[0][0] = td;
}

void FwVinsEstimator::double2vector()
{
    Vector3d origin_R0 = Utility::R2ypr(Rs[0]);
    Vector3d origin_P0 = Ps[0];

    if (failure_occur)
    {
        origin_R0 = Utility::R2ypr(last_R0);
        origin_P0 = last_P0;
        failure_occur = 0;
    }

    if(USE_IMU)
    {
        Vector3d origin_R00 = Utility::R2ypr(Quaterniond(para_Pose[0][6],
                                                          para_Pose[0][3],
                                                          para_Pose[0][4],
                                                          para_Pose[0][5]).toRotationMatrix());
        double y_diff = origin_R0.x() - origin_R00.x();
        //TODO
        Matrix3d rot_diff = Utility::ypr2R(Vector3d(y_diff, 0, 0));
        if (abs(abs(origin_R0.y()) - 90) < 1.0 || abs(abs(origin_R00.y()) - 90) < 1.0)
        {
            ROS_DEBUG("euler singular point!");
            rot_diff = Rs[0] * Quaterniond(para_Pose[0][6],
                                           para_Pose[0][3],
                                           para_Pose[0][4],
                                           para_Pose[0][5]).toRotationMatrix().transpose();
        }

        for (int i = 0; i <= WINDOW_SIZE; i++)
        {

            Rs[i] = rot_diff * Quaterniond(para_Pose[i][6], para_Pose[i][3], para_Pose[i][4], para_Pose[i][5]).normalized().toRotationMatrix();
            
            Ps[i] = rot_diff * Vector3d(para_Pose[i][0] - para_Pose[0][0],
                                    para_Pose[i][1] - para_Pose[0][1],
                                    para_Pose[i][2] - para_Pose[0][2]) + origin_P0;


                Vs[i] = rot_diff * Vector3d(para_SpeedBias[i][0],
                                            para_SpeedBias[i][1],
                                            para_SpeedBias[i][2]);

                Bas[i] = Vector3d(para_SpeedBias[i][3],
                                  para_SpeedBias[i][4],
                                  para_SpeedBias[i][5]);

                Bgs[i] = Vector3d(para_SpeedBias[i][6],
                                  para_SpeedBias[i][7],
                                  para_SpeedBias[i][8]);
            
        }
    }
    else
    {
        for (int i = 0; i <= WINDOW_SIZE; i++)
        {
            Rs[i] = Quaterniond(para_Pose[i][6], para_Pose[i][3], para_Pose[i][4], para_Pose[i][5]).normalized().toRotationMatrix();
            
            Ps[i] = Vector3d(para_Pose[i][0], para_Pose[i][1], para_Pose[i][2]);
        }
    }

    if(USE_IMU)
    {
        for (int i = 0; i < NUM_OF_CAM; i++)
        {
            tic[i] = Vector3d(para_Ex_Pose[i][0],
                              para_Ex_Pose[i][1],
                              para_Ex_Pose[i][2]);
            ric[i] = Quaterniond(para_Ex_Pose[i][6],
                                 para_Ex_Pose[i][3],
                                 para_Ex_Pose[i][4],
                                 para_Ex_Pose[i][5]).normalized().toRotationMatrix();
        }
    }

    VectorXd dep = f_manager.getDepthVector();
    for (int i = 0; i < f_manager.getFeatureCount(); i++)
        dep(i) = para_Feature[i][0];
    f_manager.setDepth(dep);

    if(USE_IMU)
        td = para_Td[0][0];

}

bool FwVinsEstimator::failureDetection()
{
    // Legacy heuristics remain disabled; a published estimate does not certify
    // convergence or trigger a reset on large drift.
    return false;
    if (f_manager.last_track_num < 2)
    {
        ROS_INFO(" little feature %d", f_manager.last_track_num);
        //return true;
    }
    if (Bas[WINDOW_SIZE].norm() > 2.5)
    {
        ROS_INFO(" big IMU acc bias estimation %f", Bas[WINDOW_SIZE].norm());
        return true;
    }
    if (Bgs[WINDOW_SIZE].norm() > 1.0)
    {
        ROS_INFO(" big IMU gyr bias estimation %f", Bgs[WINDOW_SIZE].norm());
        return true;
    }
    /*
    if (tic(0) > 1)
    {
        ROS_INFO(" big extri param estimation %d", tic(0) > 1);
        return true;
    }
    */
    Vector3d tmp_P = Ps[WINDOW_SIZE];
    if ((tmp_P - last_P).norm() > 5)
    {
        //ROS_INFO(" big translation");
        //return true;
    }
    if (abs(tmp_P.z() - last_P.z()) > 1)
    {
        //ROS_INFO(" big z translation");
        //return true; 
    }
    Matrix3d tmp_R = Rs[WINDOW_SIZE];
    Matrix3d delta_R = tmp_R.transpose() * last_R;
    Quaterniond delta_Q(delta_R);
    double delta_angle;
    delta_angle = acos(delta_Q.w()) * 2.0 / 3.14 * 180.0;
    if (delta_angle > 50)
    {
        ROS_INFO(" big delta_angle ");
        //return true;
    }
    return false;
}

void FwVinsEstimator::optimization()
{
    TicToc t_whole, t_prepare;
    vector2double();
    TicToc flapPreparation;
    // Research goal 1: the optional periodic/shared-sample IMU model enters
    // here as joint factors; the baseline below keeps its 15D IMU factor.
    if(flapping::options.enabled && USE_IMU)prepareFlapping();
    const double flapPreparationMs=flapPreparation.toc();

    // Losses belong to the estimator: solve and marginalization share the same kernels.
    ceres::Problem::Options problemOptions;
    problemOptions.loss_function_ownership = ceres::DO_NOT_TAKE_OWNERSHIP;
    ceres::Problem problem(problemOptions);
    for (int i = 0; i < frame_count + 1; i++)
    {
        ceres::LocalParameterization *local_parameterization = new PoseLocalParameterization();
        problem.AddParameterBlock(para_Pose[i], SIZE_POSE, local_parameterization);
        if(USE_IMU)
            problem.AddParameterBlock(para_SpeedBias[i], SIZE_SPEEDBIAS);
        if(USE_IMU && flapping::options.enabled)problem.AddParameterBlock(para_Flapping[i],12);
    }
    if(!USE_IMU)
        problem.SetParameterBlockConstant(para_Pose[0]);

    for (int i = 0; i < NUM_OF_CAM; i++)
    {
        ceres::LocalParameterization *local_parameterization = new PoseLocalParameterization();
        problem.AddParameterBlock(para_Ex_Pose[i], SIZE_POSE, local_parameterization);
        if ((ESTIMATE_EXTRINSIC && frame_count == WINDOW_SIZE && Vs[0].norm() > 0.2) || openExEstimation)
        {
            //ROS_INFO("estimate extinsic param");
            openExEstimation = 1;
        }
        else
        {
            //ROS_INFO("fix extinsic param");
            problem.SetParameterBlockConstant(para_Ex_Pose[i]);
        }
    }
    problem.AddParameterBlock(para_Td[0], 1);

    if (!ESTIMATE_TD || Vs[0].norm() < 0.2)
        problem.SetParameterBlockConstant(para_Td[0]);

    if (last_marginalization_info && last_marginalization_info->valid)
    {
        // construct new marginlization_factor
        MarginalizationFactor *marginalization_factor = new MarginalizationFactor(last_marginalization_info);
        problem.AddResidualBlock(marginalization_factor, NULL,
                                 last_marginalization_parameter_blocks);
    }
    if(USE_IMU)
    {
        if(flapping::options.enabled)addFlappingFactors(problem);
        else
        for (int i = 0; i < frame_count; i++)
        {
            int j = i + 1;
            if (pre_integrations[j]->sum_dt > 10.0)
                continue;
            IMUFactor* imu_factor = new IMUFactor(pre_integrations[j]);
            problem.AddResidualBlock(imu_factor, imuLoss.get(), para_Pose[i], para_SpeedBias[i], para_Pose[j], para_SpeedBias[j]);
        }
    }

    int f_m_cnt = 0;
    int feature_index = -1;
    for (auto &it_per_id : f_manager.feature)
    {
        it_per_id.used_num = it_per_id.feature_per_frame.size();
        if (!f_manager.usableForBA(it_per_id))
            continue;
 
        ++feature_index;

        int imu_i = it_per_id.start_frame, imu_j = imu_i - 1;
        
        Vector3d pts_i = it_per_id.feature_per_frame[0].point;

        for (auto &it_per_frame : it_per_id.feature_per_frame)
        {
            imu_j++;
            if (imu_i != imu_j)
            {
                Vector3d pts_j = it_per_frame.point;
                ProjectionTwoFrameOneCamFactor *f_td = new ProjectionTwoFrameOneCamFactor(pts_i, pts_j, it_per_id.feature_per_frame[0].velocity, it_per_frame.velocity,
                                                                 it_per_id.feature_per_frame[0].cur_td, it_per_frame.cur_td);
                problem.AddResidualBlock(f_td, visualLoss.get(), para_Pose[imu_i], para_Pose[imu_j], para_Ex_Pose[0], para_Feature[feature_index], para_Td[0]);
            }

            if(STEREO && it_per_frame.is_stereo)
            {                
                Vector3d pts_j_right = it_per_frame.pointRight;
                if(imu_i != imu_j)
                {
                    ProjectionTwoFrameTwoCamFactor *f = new ProjectionTwoFrameTwoCamFactor(pts_i, pts_j_right, it_per_id.feature_per_frame[0].velocity, it_per_frame.velocityRight,
                                                                 it_per_id.feature_per_frame[0].cur_td, it_per_frame.cur_td);
                    problem.AddResidualBlock(f, visualLoss.get(), para_Pose[imu_i], para_Pose[imu_j], para_Ex_Pose[0], para_Ex_Pose[1], para_Feature[feature_index], para_Td[0]);
                }
                else
                {
                    ProjectionOneFrameTwoCamFactor *f = new ProjectionOneFrameTwoCamFactor(pts_i, pts_j_right, it_per_id.feature_per_frame[0].velocity, it_per_frame.velocityRight,
                                                                 it_per_id.feature_per_frame[0].cur_td, it_per_frame.cur_td);
                    problem.AddResidualBlock(f, visualLoss.get(), para_Ex_Pose[0], para_Ex_Pose[1], para_Feature[feature_index], para_Td[0]);
                }
               
            }
            f_m_cnt++;
        }
    }

    ROS_DEBUG("visual measurement count: %d", f_m_cnt);
    //printf("prepare for ceres: %f \n", t_prepare.toc());

    ceres::Solver::Options options;
    options.linear_solver_type = ceres::DENSE_SCHUR;
    options.dense_linear_algebra_library_type = USE_GPU_CERES ? ceres::CUDA : ceres::EIGEN;

    //options.num_threads = 2;
    options.trust_region_strategy_type = ceres::DOGLEG;
    options.max_num_iterations = NUM_ITERATIONS;
    //options.use_explicit_schur_complement = true;
    //options.minimizer_progress_to_stdout = true;
    //options.use_nonmonotonic_steps = true;


    if (marginalization_flag == MARGIN_OLD)
        options.max_solver_time_in_seconds = SOLVER_TIME * 4.0 / 5.0;
    else
        options.max_solver_time_in_seconds = SOLVER_TIME;
    const double factorBuildMs=t_whole.toc();
    TicToc t_solver;
    ceres::Solver::Summary summary;
    ceres::Solve(options, &problem, &summary);
    const double flapSolverMs=t_solver.toc();
    if (DEPTH_ADMISSION_DIAGNOSTICS) {
        depthBuildMs=factorBuildMs; depthInitialCost=summary.initial_cost; depthFinalCost=summary.final_cost;
    }
    auto writeFlappingDiagnostics=[&](){if(flappingDiagnostics.is_open()) {
        double backlog=0.;size_t queued=0;
        {std::lock_guard<std::mutex>lock(mBuf);if(!accBuf.empty())backlog=std::max(0.,accBuf.back().first-curTime);queued=featureBuf.size();}
        int explicitSamples=0,clippedAxes=0;
        std::set<double*>unique;
        for(int j=1;j<=frame_count;++j)if(flappingPreintegrations[j])for(auto&r:flappingPreintegrations[j]->explicit_samples)if(unique.insert(r->latent_correction).second) {
            ++explicitSamples;for(int s:r->clipped)clippedAxes+=(s!=0);
        }
        flappingDiagnostics<<diagnosticsSegment<<','<<Headers[frame_count]<<','<<intervalProfile.frequency<<','<<intervalProfile.confidence<<','<<intervalProfile.period<<','<<flapPreparationMs<<','<<flapSolverMs<<','<<t_whole.toc()<<',';
        flappingDiagnostics<<backlog<<','<<queued<<','<<explicitSamples<<','<<clippedAxes<<','<<Eigen::Map<const flapping::V12>(para_Flapping[frame_count]).norm()<<','<<summary.iterations.size()<<','<<summary.IsSolutionUsable()<<','<<intervalProfile.range_conflicts<<','<<flapping::options.enabled<<'\n';
        flappingDiagnostics.flush();
    }};
    //cout << summary.BriefReport() << endl;
    ROS_DEBUG("Iterations : %d", static_cast<int>(summary.iterations.size()));
    //printf("solver costs: %f \n", t_solver.toc());

    double2vector();
    // Evaluate diagnostics before replacing/deleting the old marginalization prior.
    writeMechanismDiagnostics(problem,summary,factorBuildMs,flapSolverMs,t_whole.toc());
    //printf("frame_count: %d \n", frame_count);

    if(frame_count < WINDOW_SIZE)
        {writeFlappingDiagnostics();return;}
    
    TicToc t_whole_marginalization;
    if (marginalization_flag == MARGIN_OLD)
    {
        MarginalizationInfo *marginalization_info = new MarginalizationInfo();
        vector2double();

        if (last_marginalization_info && last_marginalization_info->valid)
        {
            vector<int> drop_set;
            for (int i = 0; i < static_cast<int>(last_marginalization_parameter_blocks.size()); i++)
            {
                bool dropRaw=false;
                if(flapping::options.enabled)for(auto&r:flappingPriorSamples)if(r->latent_correction==last_marginalization_parameter_blocks[i]) {
                    bool survives=false;
                    for(int k=2;k<=frame_count;++k)if(flappingPreintegrations[k])for(auto&s:flappingPreintegrations[k]->explicit_samples)survives|=(s==r);
                    dropRaw=!survives;
                }
                if (last_marginalization_parameter_blocks[i] == para_Pose[0] ||
                    last_marginalization_parameter_blocks[i] == para_SpeedBias[0] ||
                    (flapping::options.enabled && last_marginalization_parameter_blocks[i]==para_Flapping[0]) || dropRaw)
                    drop_set.push_back(i);
            }
            // construct new marginlization_factor
            MarginalizationFactor *marginalization_factor = new MarginalizationFactor(last_marginalization_info);
            ResidualBlockInfo *residual_block_info = new ResidualBlockInfo(marginalization_factor, NULL,
                                                                           last_marginalization_parameter_blocks,
                                                                           drop_set);
            marginalization_info->addResidualBlockInfo(residual_block_info);
        }

        if(USE_IMU)
        {
            if(flapping::options.enabled)marginalizeFlapping(marginalization_info);
            else if (pre_integrations[1]->sum_dt < 10.0)
            {
                IMUFactor* imu_factor = new IMUFactor(pre_integrations[1]);
                ResidualBlockInfo *residual_block_info = new ResidualBlockInfo(imu_factor, imuLoss.get(),
                                                                           vector<double *>{para_Pose[0], para_SpeedBias[0], para_Pose[1], para_SpeedBias[1]},
                                                                           vector<int>{0, 1});
                marginalization_info->addResidualBlockInfo(residual_block_info);
            }
        }

        {
            int feature_index = -1;
            for (auto &it_per_id : f_manager.feature)
            {
                it_per_id.used_num = it_per_id.feature_per_frame.size();
                if (!f_manager.usableForBA(it_per_id))
                    continue;

                ++feature_index;

                int imu_i = it_per_id.start_frame, imu_j = imu_i - 1;
                if (imu_i != 0)
                    continue;

                Vector3d pts_i = it_per_id.feature_per_frame[0].point;

                for (auto &it_per_frame : it_per_id.feature_per_frame)
                {
                    imu_j++;
                    if(imu_i != imu_j)
                    {
                        Vector3d pts_j = it_per_frame.point;
                        ProjectionTwoFrameOneCamFactor *f_td = new ProjectionTwoFrameOneCamFactor(pts_i, pts_j, it_per_id.feature_per_frame[0].velocity, it_per_frame.velocity,
                                                                          it_per_id.feature_per_frame[0].cur_td, it_per_frame.cur_td);
                        ResidualBlockInfo *residual_block_info = new ResidualBlockInfo(f_td, visualLoss.get(),
                                                                                        vector<double *>{para_Pose[imu_i], para_Pose[imu_j], para_Ex_Pose[0], para_Feature[feature_index], para_Td[0]},
                                                                                        vector<int>{0, 3});
                        marginalization_info->addResidualBlockInfo(residual_block_info);
                    }
                    if(STEREO && it_per_frame.is_stereo)
                    {
                        Vector3d pts_j_right = it_per_frame.pointRight;
                        if(imu_i != imu_j)
                        {
                            ProjectionTwoFrameTwoCamFactor *f = new ProjectionTwoFrameTwoCamFactor(pts_i, pts_j_right, it_per_id.feature_per_frame[0].velocity, it_per_frame.velocityRight,
                                                                          it_per_id.feature_per_frame[0].cur_td, it_per_frame.cur_td);
                            ResidualBlockInfo *residual_block_info = new ResidualBlockInfo(f, visualLoss.get(),
                                                                                           vector<double *>{para_Pose[imu_i], para_Pose[imu_j], para_Ex_Pose[0], para_Ex_Pose[1], para_Feature[feature_index], para_Td[0]},
                                                                                           vector<int>{0, 4});
                            marginalization_info->addResidualBlockInfo(residual_block_info);
                        }
                        else
                        {
                            ProjectionOneFrameTwoCamFactor *f = new ProjectionOneFrameTwoCamFactor(pts_i, pts_j_right, it_per_id.feature_per_frame[0].velocity, it_per_frame.velocityRight,
                                                                          it_per_id.feature_per_frame[0].cur_td, it_per_frame.cur_td);
                            ResidualBlockInfo *residual_block_info = new ResidualBlockInfo(f, visualLoss.get(),
                                                                                           vector<double *>{para_Ex_Pose[0], para_Ex_Pose[1], para_Feature[feature_index], para_Td[0]},
                                                                                           vector<int>{2});
                            marginalization_info->addResidualBlockInfo(residual_block_info);
                        }
                    }
                }
            }
        }

        TicToc t_pre_margin;
        marginalization_info->preMarginalize();
        ROS_DEBUG("pre marginalization %f ms", t_pre_margin.toc());
        
        TicToc t_margin;
        marginalization_info->marginalize();
        ROS_DEBUG("marginalization %f ms", t_margin.toc());

        std::unordered_map<long, double *> addr_shift;
        for (int i = 1; i <= WINDOW_SIZE; i++)
        {
            addr_shift[reinterpret_cast<long>(para_Pose[i])] = para_Pose[i - 1];
            if(USE_IMU)
                addr_shift[reinterpret_cast<long>(para_SpeedBias[i])] = para_SpeedBias[i - 1];
        }
        for (int i = 0; i < NUM_OF_CAM; i++)
            addr_shift[reinterpret_cast<long>(para_Ex_Pose[i])] = para_Ex_Pose[i];

        addr_shift[reinterpret_cast<long>(para_Td[0])] = para_Td[0];
        if(flapping::options.enabled)shiftFlappingAddresses(addr_shift);

        vector<double *> parameter_blocks = marginalization_info->getParameterBlocks(addr_shift);

        if (last_marginalization_info)
        {
            delete last_marginalization_info;
            last_marginalization_info = nullptr;
        }
        last_marginalization_info = marginalization_info;
        last_marginalization_parameter_blocks = parameter_blocks;
        if(flapping::options.enabled)retainFlappingPrior();
        
    }
    else
    {
        if (last_marginalization_info &&
            std::count(std::begin(last_marginalization_parameter_blocks), std::end(last_marginalization_parameter_blocks), para_Pose[WINDOW_SIZE - 1]))
        {

            MarginalizationInfo *marginalization_info = new MarginalizationInfo();
            vector2double();
            if (last_marginalization_info && last_marginalization_info->valid)
            {
                vector<int> drop_set;
                for (int i = 0; i < static_cast<int>(last_marginalization_parameter_blocks.size()); i++)
                {
                    assert(last_marginalization_parameter_blocks[i] != para_SpeedBias[WINDOW_SIZE - 1]);
                    if (last_marginalization_parameter_blocks[i] == para_Pose[WINDOW_SIZE - 1])
                        drop_set.push_back(i);
                }
                // construct new marginlization_factor
                MarginalizationFactor *marginalization_factor = new MarginalizationFactor(last_marginalization_info);
                ResidualBlockInfo *residual_block_info = new ResidualBlockInfo(marginalization_factor, NULL,
                                                                               last_marginalization_parameter_blocks,
                                                                               drop_set);

                marginalization_info->addResidualBlockInfo(residual_block_info);
            }

            TicToc t_pre_margin;
            ROS_DEBUG("begin marginalization");
            marginalization_info->preMarginalize();
            ROS_DEBUG("end pre marginalization, %f ms", t_pre_margin.toc());

            TicToc t_margin;
            ROS_DEBUG("begin marginalization");
            marginalization_info->marginalize();
            ROS_DEBUG("end marginalization, %f ms", t_margin.toc());
            
            std::unordered_map<long, double *> addr_shift;
            for (int i = 0; i <= WINDOW_SIZE; i++)
            {
                if (i == WINDOW_SIZE - 1)
                    continue;
                else if (i == WINDOW_SIZE)
                {
                    addr_shift[reinterpret_cast<long>(para_Pose[i])] = para_Pose[i - 1];
                    if(USE_IMU)
                        addr_shift[reinterpret_cast<long>(para_SpeedBias[i])] = para_SpeedBias[i - 1];
                }
                else
                {
                    addr_shift[reinterpret_cast<long>(para_Pose[i])] = para_Pose[i];
                    if(USE_IMU)
                        addr_shift[reinterpret_cast<long>(para_SpeedBias[i])] = para_SpeedBias[i];
                }
            }
            for (int i = 0; i < NUM_OF_CAM; i++)
                addr_shift[reinterpret_cast<long>(para_Ex_Pose[i])] = para_Ex_Pose[i];

            addr_shift[reinterpret_cast<long>(para_Td[0])] = para_Td[0];

            
            vector<double *> parameter_blocks = marginalization_info->getParameterBlocks(addr_shift);
            if (last_marginalization_info)
            {
                delete last_marginalization_info;
                last_marginalization_info = nullptr;
            }
            last_marginalization_info = marginalization_info;
            last_marginalization_parameter_blocks = parameter_blocks;
            
        }
    }
    //printf("whole marginalization costs: %f \n", t_whole_marginalization.toc());
    //printf("whole time for ceres: %f \n", t_whole.toc());
    if (DEPTH_ADMISSION_DIAGNOSTICS) depthMargMs=t_whole_marginalization.toc();
    writeFlappingDiagnostics();
}

void FwVinsEstimator::slideWindow()
{
    TicToc t_margin;
    if (marginalization_flag == MARGIN_OLD)
    {
        double t_0 = Headers[0];
        back_R0 = Rs[0];
        back_P0 = Ps[0];
        if (frame_count == WINDOW_SIZE)
        {
            for (int i = 0; i < WINDOW_SIZE; i++)
            {
                Headers[i] = Headers[i + 1];
                Rs[i].swap(Rs[i + 1]);
                Ps[i].swap(Ps[i + 1]);
                if(USE_IMU)
                {
                    std::swap(pre_integrations[i], pre_integrations[i + 1]);

                    dt_buf[i].swap(dt_buf[i + 1]);
                    linear_acceleration_buf[i].swap(linear_acceleration_buf[i + 1]);
                    angular_velocity_buf[i].swap(angular_velocity_buf[i + 1]);

                    Vs[i].swap(Vs[i + 1]);
                    Bas[i].swap(Bas[i + 1]);
                    Bgs[i].swap(Bgs[i + 1]);
                    std::swap(flappingPreintegrations[i],flappingPreintegrations[i+1]);
                    for(int a=0;a<12;++a)std::swap(para_Flapping[i][a],para_Flapping[i+1][a]);
                }
            }
            Headers[WINDOW_SIZE] = Headers[WINDOW_SIZE - 1];
            Ps[WINDOW_SIZE] = Ps[WINDOW_SIZE - 1];
            Rs[WINDOW_SIZE] = Rs[WINDOW_SIZE - 1];

            if(USE_IMU)
            {
                Vs[WINDOW_SIZE] = Vs[WINDOW_SIZE - 1];
                Bas[WINDOW_SIZE] = Bas[WINDOW_SIZE - 1];
                Bgs[WINDOW_SIZE] = Bgs[WINDOW_SIZE - 1];
                flappingPreintegrations[WINDOW_SIZE].reset();
                Eigen::Map<flapping::V12> next(para_Flapping[WINDOW_SIZE]);
                next=Eigen::Map<const flapping::V12>(para_Flapping[WINDOW_SIZE-1]);

                delete pre_integrations[WINDOW_SIZE];
                pre_integrations[WINDOW_SIZE] = nullptr;
                pre_integrations[WINDOW_SIZE] = new IntegrationBase{acc_0, gyr_0, Bas[WINDOW_SIZE], Bgs[WINDOW_SIZE]};

                dt_buf[WINDOW_SIZE].clear();
                linear_acceleration_buf[WINDOW_SIZE].clear();
                angular_velocity_buf[WINDOW_SIZE].clear();
            }

            if (true || solver_flag == INITIAL)
            {
                map<double, ImageFrame>::iterator it_0;
                it_0 = all_image_frame.find(t_0);
                if(it_0!=all_image_frame.end()) {
                    for(auto it=all_image_frame.begin();it!=it_0;++it)delete it->second.pre_integration;
                    delete it_0->second.pre_integration;
                    it_0->second.pre_integration = nullptr;
                    all_image_frame.erase(all_image_frame.begin(), it_0);
                }
            }
            slideWindowOld();
        }
    }
    else
    {
        if (frame_count == WINDOW_SIZE)
        {
            Headers[frame_count - 1] = Headers[frame_count];
            Ps[frame_count - 1] = Ps[frame_count];
            Rs[frame_count - 1] = Rs[frame_count];

            if(USE_IMU)
            {
                for (unsigned int i = 0; i < dt_buf[frame_count].size(); i++)
                {
                    double tmp_dt = dt_buf[frame_count][i];
                    Vector3d tmp_linear_acceleration = linear_acceleration_buf[frame_count][i];
                    Vector3d tmp_angular_velocity = angular_velocity_buf[frame_count][i];

                    pre_integrations[frame_count - 1]->push_back(tmp_dt, tmp_linear_acceleration, tmp_angular_velocity);

                    dt_buf[frame_count - 1].push_back(tmp_dt);
                    linear_acceleration_buf[frame_count - 1].push_back(tmp_linear_acceleration);
                    angular_velocity_buf[frame_count - 1].push_back(tmp_angular_velocity);
                }

                Vs[frame_count - 1] = Vs[frame_count];
                Bas[frame_count - 1] = Bas[frame_count];
                Bgs[frame_count - 1] = Bgs[frame_count];

                delete pre_integrations[WINDOW_SIZE];
                pre_integrations[WINDOW_SIZE] = nullptr;
                pre_integrations[WINDOW_SIZE] = new IntegrationBase{acc_0, gyr_0, Bas[WINDOW_SIZE], Bgs[WINDOW_SIZE]};

                dt_buf[WINDOW_SIZE].clear();
                linear_acceleration_buf[WINDOW_SIZE].clear();
                angular_velocity_buf[WINDOW_SIZE].clear();
            }
            slideWindowNew();
        }
    }
}

void FwVinsEstimator::slideWindowNew()
{
    sum_of_front++;
    f_manager.removeFront(frame_count);
}

void FwVinsEstimator::slideWindowOld()
{
    sum_of_back++;

    bool shift_depth = solver_flag == NON_LINEAR ? true : false;
    if (shift_depth)
    {
        Matrix3d R0, R1;
        Vector3d P0, P1;
        R0 = back_R0 * ric[0];
        R1 = Rs[0] * ric[0];
        P0 = back_P0 + back_R0 * tic[0];
        P1 = Ps[0] + Rs[0] * tic[0];
        f_manager.removeBackShiftDepth(R0, P0, R1, P1);
    }
    else
        f_manager.removeBack();
}


void FwVinsEstimator::getPoseInWorldFrame(Eigen::Matrix4d &T)
{
    T = Eigen::Matrix4d::Identity();
    T.block<3, 3>(0, 0) = Rs[frame_count];
    T.block<3, 1>(0, 3) = Ps[frame_count];
}

void FwVinsEstimator::getPoseInWorldFrame(int index, Eigen::Matrix4d &T)
{
    T = Eigen::Matrix4d::Identity();
    T.block<3, 3>(0, 0) = Rs[index];
    T.block<3, 1>(0, 3) = Ps[index];
}

void FwVinsEstimator::predictPtsInNextFrame()
{
    //printf("predict pts in next frame\n");
    if(frame_count < 2)
        return;
    // predict next pose. Assume constant velocity motion
    Eigen::Matrix4d curT, prevT, nextT;
    getPoseInWorldFrame(curT);
    getPoseInWorldFrame(frame_count - 1, prevT);
    nextT = curT * (prevT.inverse() * curT);
    map<int, Eigen::Vector3d> predictPts;

    for (auto &it_per_id : f_manager.feature)
    {
        if(it_per_id.estimated_depth > 0)
        {
            int firstIndex = it_per_id.start_frame;
            int lastIndex = it_per_id.start_frame + it_per_id.feature_per_frame.size() - 1;
            //printf("cur frame index  %d last frame index %d\n", frame_count, lastIndex);
            if((int)it_per_id.feature_per_frame.size() >= 2 && lastIndex == frame_count)
            {
                double depth = it_per_id.estimated_depth;
                Vector3d pts_j = ric[0] * (depth * it_per_id.feature_per_frame[0].point) + tic[0];
                Vector3d pts_w = Rs[firstIndex] * pts_j + Ps[firstIndex];
                Vector3d pts_local = nextT.block<3, 3>(0, 0).transpose() * (pts_w - nextT.block<3, 1>(0, 3));
                Vector3d pts_cam = ric[0].transpose() * (pts_local - tic[0]);
                int ptsIndex = it_per_id.feature_id;
                predictPts[ptsIndex] = pts_cam;
            }
        }
    }
    std::lock_guard<std::mutex> trackerLock(mTracker);
    featureTracker.setPrediction(predictPts);
    //printf("estimator output %d predict pts\n",(int)predictPts.size());
}

double FwVinsEstimator::reprojectionError(Matrix3d &Ri, Vector3d &Pi, Matrix3d &rici, Vector3d &tici,
                                 Matrix3d &Rj, Vector3d &Pj, Matrix3d &ricj, Vector3d &ticj, 
                                 double depth, Vector3d &uvi, Vector3d &uvj)
{
    Vector3d pts_w = Ri * (rici * (depth * uvi) + tici) + Pi;
    Vector3d pts_cj = ricj.transpose() * (Rj.transpose() * (pts_w - Pj) - ticj);
    Vector2d residual = (pts_cj / pts_cj.z()).head<2>() - uvj.head<2>();
    double rx = residual.x();
    double ry = residual.y();
    return sqrt(rx * rx + ry * ry);
}

void FwVinsEstimator::outliersRejection(set<int> &removeIndex)
{
    depthReprojCount = 0; depthReprojSsq = 0.;
    //return;
    int feature_index = -1;
    for (auto &it_per_id : f_manager.feature)
    {
        double err = 0;
        int errCnt = 0;
        it_per_id.used_num = it_per_id.feature_per_frame.size();
        if (!f_manager.usableForBA(it_per_id))
            continue;
        feature_index ++;
        int imu_i = it_per_id.start_frame, imu_j = imu_i - 1;
        Vector3d pts_i = it_per_id.feature_per_frame[0].point;
        double depth = it_per_id.estimated_depth;
        for (auto &it_per_frame : it_per_id.feature_per_frame)
        {
            imu_j++;
            if (imu_i != imu_j)
            {
                Vector3d pts_j = it_per_frame.point;             
                double tmp_error = reprojectionError(Rs[imu_i], Ps[imu_i], ric[0], tic[0], 
                                                    Rs[imu_j], Ps[imu_j], ric[0], tic[0],
                                                    depth, pts_i, pts_j);
                err += tmp_error;
                errCnt++;
                if (DEPTH_ADMISSION_DIAGNOSTICS) { ++depthReprojCount; depthReprojSsq += tmp_error*tmp_error; }
                //printf("tmp_error %f\n", FOCAL_LENGTH / 1.5 * tmp_error);
            }
            // need to rewrite projecton factor.........
            if(STEREO && it_per_frame.is_stereo)
            {
                
                Vector3d pts_j_right = it_per_frame.pointRight;
                if(imu_i != imu_j)
                {            
                    double tmp_error = reprojectionError(Rs[imu_i], Ps[imu_i], ric[0], tic[0], 
                                                        Rs[imu_j], Ps[imu_j], ric[1], tic[1],
                                                        depth, pts_i, pts_j_right);
                    err += tmp_error;
                    errCnt++;
                    //printf("tmp_error %f\n", FOCAL_LENGTH / 1.5 * tmp_error);
                }
                else
                {
                    double tmp_error = reprojectionError(Rs[imu_i], Ps[imu_i], ric[0], tic[0], 
                                                        Rs[imu_j], Ps[imu_j], ric[1], tic[1],
                                                        depth, pts_i, pts_j_right);
                    err += tmp_error;
                    errCnt++;
                    //printf("tmp_error %f\n", FOCAL_LENGTH / 1.5 * tmp_error);
                }       
            }
        }
        double ave_err = err / errCnt;
        if(ave_err * FOCAL_LENGTH > 3)
            removeIndex.insert(it_per_id.feature_id);

    }
}

void FwVinsEstimator::fastPredictIMU(double t, Eigen::Vector3d linear_acceleration, Eigen::Vector3d angular_velocity)
{
    double dt = t - latest_time;
    if(!(dt>0.) || !std::isfinite(dt))return;
    if(flapping::options.enabled) {
        const flapping::V6 c=flapping::basis(latestFlappingFrequencyHz,t-latestFlappingReferenceTime)*latestFlappingCoefficients;
        linear_acceleration-=c.head<3>();angular_velocity-=c.tail<3>();
    }
    latest_time = t;
    Eigen::Vector3d un_acc_0 = latest_Q * (latest_acc_0 - latest_Ba) - g;
    Eigen::Vector3d un_gyr = 0.5 * (latest_gyr_0 + angular_velocity) - latest_Bg;
    latest_Q = (latest_Q * flapping::exp(un_gyr * dt)).normalized();
    Eigen::Vector3d un_acc_1 = latest_Q * (linear_acceleration - latest_Ba) - g;
    Eigen::Vector3d un_acc = 0.5 * (un_acc_0 + un_acc_1);
    latest_P = latest_P + dt * latest_V + 0.5 * dt * dt * un_acc;
    latest_V = latest_V + dt * un_acc;
    latest_acc_0 = linear_acceleration;
    latest_gyr_0 = angular_velocity;
}

void FwVinsEstimator::updateLatestStates()
{
    mPropagate.lock();
    latest_time = Headers[frame_count] + td;
    latestFlappingReferenceTime=latest_time;
    latestFlappingCoefficients=Eigen::Map<const flapping::V12>(para_Flapping[frame_count]);
    latestFlappingFrequencyHz=flappingPreintegrations[frame_count-1] ? flappingPreintegrations[frame_count-1]->profile.frequency : 0.;
    latest_P = Ps[frame_count];
    latest_Q = Rs[frame_count];
    latest_V = Vs[frame_count];
    latest_Ba = Bas[frame_count];
    latest_Bg = Bgs[frame_count];
    latest_acc_0 = acc_0;
    latest_gyr_0 = gyr_0;
    if(flapping::options.enabled) {
        const flapping::V6 c=flapping::basis(latestFlappingFrequencyHz,0.)*latestFlappingCoefficients;
        latest_acc_0-=c.head<3>();latest_gyr_0-=c.tail<3>();
    }
    mBuf.lock();
    queue<pair<double, Eigen::Vector3d>> tmp_accBuf = accBuf;
    queue<pair<double, Eigen::Vector3d>> tmp_gyrBuf = gyrBuf;
    mBuf.unlock();
    while(!tmp_accBuf.empty())
    {
        double t = tmp_accBuf.front().first;
        Eigen::Vector3d acc = tmp_accBuf.front().second;
        Eigen::Vector3d gyr = tmp_gyrBuf.front().second;
        fastPredictIMU(t, acc, gyr);
        tmp_accBuf.pop();
        tmp_gyrBuf.pop();
    }
    mPropagate.unlock();
}
