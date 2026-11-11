#include "drt_seed_bridge.h"
#include "initMethod/drtLooselyCoupled.h"
#include "initMethod/drtTightlyCoupled.h"
#include <memory>
#include <mutex>

// Privately renamed by this target's compile definitions, never VINS globals.
Eigen::Vector3d G(0.,0.,9.81007);
int FOCAL_LENGTH=460;
double MIN_PARALLAX=10./460.;

namespace drt_seed_core {
Candidate solve(const Window &input) {
    // Original DRT-l reads a global nominal gravity. Serialize only this core;
    // no live estimator state or global VINS calibration is modified.
    static std::mutex mutex;std::lock_guard<std::mutex> lock(mutex);
    Candidate result;
    try {
        G=Eigen::Vector3d(0.,0.,input.gravity_norm);
        vio::IMUCalibParam calibration(input.camera_rotation,input.camera_translation,
            input.gyr_noise,input.acc_noise,input.gyr_walk,input.acc_walk);
        std::unique_ptr<DRT::drtVioInit> owner;
        if(input.tightly_coupled)owner.reset(new DRT::drtTightlyCoupled(input.camera_rotation,input.camera_translation));
        else owner.reset(new DRT::drtLooselyCoupled(input.camera_rotation,input.camera_translation));
        auto &initializer=*owner;
        for(double time:input.times)initializer.local_active_frames.insert(time);
        initializer.recomputeFrameId();
        for(const auto &obs:input.observations) {
            auto &track=initializer.SFMConstruct[obs.id];track.feature_id=obs.id;
            FeaturePerFrame observation;observation.normalpoint=obs.bearing;
            observation.uv.setZero();observation.velocity.setZero();observation.cur_td=0.;
            track.obs[input.times.at(obs.frame)]=observation;
        }
        for(size_t k=0;k<input.intervals.size();++k) {
            vio::IMUPreintegrated integrated(vio::IMUBias(),&calibration,input.times.at(k),input.times.at(k+1));
            for(const auto &sample:input.intervals[k])integrated.integrate_new_measurement(sample.gyro,sample.acceleration,sample.dt);
            initializer.imu_meas.push_back(integrated);
        }
        if(!initializer.process())return result;
        result.positions=initializer.position;result.velocities=initializer.velocity;result.rotations=initializer.rotation;
        result.gravity=initializer.gravity;result.ba=initializer.biasa;result.bg=initializer.biasg;
        result.solved=true;result.reason="upstream_returned_true";
    } catch(const std::exception &error) {result.reason=error.what();}
    return result;
}
}
