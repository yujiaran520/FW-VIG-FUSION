#include "structureless_internal.h"
#include "static_initializer.h"
#include <set>
#include <cmath>

namespace structureless {
bool validateHandoff(const Input &in,const Options &o,Result &r) {
    r.stage="handoff";
    if(!r.gravity.allFinite() || std::abs(r.gravity.norm()-in.gravity_norm)>1e-6*in.gravity_norm)
        return fail(r,"invalid_final_gravity");
    for(const auto &state:r.states) {
        if(!state.position().allFinite() || !state.rotation().coeffs().allFinite() ||
           !state.velocity().allFinite() || !state.ba().allFinite() || !state.bg().allFinite() ||
           std::abs(state.rotation().norm()-1.)>1e-6)return fail(r,"nonfinite_final_state");
        if(state.velocity().norm()>o.max_speed_mps || state.ba().norm()>o.max_acc_bias || state.bg().norm()>o.max_gyr_bias)
            return fail(r,"state_physical_gate_failed");
    }
    int eligible=0;
    std::map<int,double> depths;
    // This post-solve structure recovery is exclusively a handoff check. Neither
    // the DRT seed nor the nonlinear objective contains landmark/depth variables.
    for(const auto &track:in.tracks) {
        if(track.observations.size()<4)continue; // original backend optimizes tracks with >=4 observations
        ++eligible;
        Eigen::Matrix3d a=Eigen::Matrix3d::Zero();Eigen::Vector3d b=Eigen::Vector3d::Zero();
        for(const auto &ob:track.observations) {
            const auto &state=r.states[ob.frame];
            const Eigen::Vector3d u=state.rotation()*(in.camera_rotation*ob.point.normalized());
            const Eigen::Vector3d center=state.position()+state.rotation()*in.camera_translation;
            const Eigen::Matrix3d m=Eigen::Matrix3d::Identity()-u*u.transpose();a+=m;b+=m*center;
        }
        Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eig(a);
        if(eig.info()!=Eigen::Success || eig.eigenvalues()[0]<1e-8)continue;
        const Eigen::Vector3d point=a.ldlt().solve(b);
        if(!point.allFinite())continue;
        bool valid=true;double first_depth=0.;
        for(const auto &ob:track.observations) {
            const auto &state=r.states[ob.frame];
            const Eigen::Vector3d local=in.camera_rotation.transpose()*(state.rotation().conjugate()*(point-state.position())-in.camera_translation);
            if(local.z()<=1e-6 || !local.allFinite()){valid=false;break;}
            const double error=(local.head<2>()/local.z()-ob.point.head<2>()).norm()*in.focal_length/o.pixel_sigma;
            if(error>o.max_visual_rms){valid=false;break;}
            if(ob.frame==track.observations.front().frame)first_depth=local.z();
        }
        if(valid)depths[track.id]=first_depth;
    }
    r.valid_depths=depths.size();
    if(eligible<o.min_tracks || r.valid_depths<o.min_tracks ||
       r.valid_depths<o.min_depth_fraction*eligible)return fail(r,"insufficient_handoff_depths");
    r.depths=std::move(depths);
    return true;
}

bool sampleUsable(const Input &in, const Options &o, const Eigen::Vector3d &acc, const Eigen::Vector3d &gyr) {
    if (!acc.allFinite() || !gyr.allFinite())
        return false;
    if (o.reject_clipped_imu) {
        for (int axis = 0; axis < 6; ++axis) {
            const double limit = in.clipping_limits[axis];
            const double value = axis < 3 ? acc[axis] : gyr[axis-3];
            if (limit > 0. && std::abs(value) >= limit * (1. - 1e-6))
                return false;
        }
    }
    return true;
}

static Result initializeDynamic(const Input &in,const Options &o) {
    Result r;const auto begin=Clock::now();
    auto finish=[&]() {r.total_ms=milliseconds(begin);return r;};
    try {
        o.validate();
        const size_t n=in.times.size();
        if(n<4 || n>50 || in.intervals.size()+1!=n || in.tracks.size()>10000) {
            fail(r,"invalid_window_dimensions");return finish();
        }
        if(!std::isfinite(in.gravity_norm) || in.gravity_norm<=0. || !std::isfinite(in.focal_length) || in.focal_length<=0. ||
           !in.camera_rotation.allFinite() || !in.camera_translation.allFinite() ||
           (in.camera_rotation.transpose()*in.camera_rotation-Eigen::Matrix3d::Identity()).norm()>1e-6 ||
           std::abs(in.camera_rotation.determinant()-1.)>1e-6 || !in.clipping_limits.allFinite() ||
           (in.clipping_limits.array()<0.).any()) {fail(r,"invalid_calibration");return finish();}
        for(size_t k=0;k<n;++k)if(!std::isfinite(in.times[k]) || (k && in.times[k]<=in.times[k-1])) {
            fail(r,"invalid_image_times");return finish();
        }
        std::set<int> ids;
        for(const auto &track:in.tracks) {
            int previous=-1;
            if(!ids.insert(track.id).second || track.observations.empty()){fail(r,"invalid_track_id");return finish();}
            for(const auto &ob:track.observations) {
                if(ob.frame<=previous || ob.frame<0 || ob.frame>=static_cast<int>(n) || !ob.point.allFinite() ||
                   std::abs(ob.point.z()-1.)>1e-6){fail(r,"invalid_feature_observation");return finish();}
                previous=ob.frame;
            }
        }
        const double span=in.times.back()-in.times.front();
        if(span<o.min_span_s || span>o.max_span_s){fail(r,"window_span_outside_bounds");return finish();}
        for(size_t k=0;k<n-1;++k) {
            const auto *source=in.intervals[k];
            if(!source || !std::isfinite(source->sum_dt) || std::abs(source->sum_dt-(in.times[k+1]-in.times[k]))>1e-6 ||
               source->dt_buf.empty() || source->dt_buf.size()!=source->acc_buf.size() || source->dt_buf.size()!=source->gyr_buf.size()) {
                fail(r,"invalid_imu_interval");return finish();
            }
            if(!sampleUsable(in,o,source->linearized_acc,source->linearized_gyr)){fail(r,"suspect_or_invalid_imu_sample");return finish();}
            for(size_t j=0;j<source->dt_buf.size();++j)if(!std::isfinite(source->dt_buf[j]) || source->dt_buf[j]<=0. ||
                !sampleUsable(in,o,source->acc_buf[j],source->gyr_buf[j])){fail(r,"suspect_or_invalid_imu_sample");return finish();}
        }
        Preintegrations pre;
        for(const auto *source:in.intervals) {
            pre.emplace_back(new IntegrationBase(*source));
            pre.back()->repropagate(Eigen::Vector3d::Zero(),Eigen::Vector3d::Zero());
        }
        if(!seed(in,o,pre,r))return finish();
        r.seed_solved=true;
        if(r.gyro_bias.norm()>o.max_gyr_bias) {
            fail(r,"state_physical_gate_failed");return finish();
        }
        if(!refine(in,o,pre,r) || !validateHandoff(in,o,r))return finish();
        r.success=true;r.stage="accepted";r.reason="accepted";
    } catch(const std::exception &error) {
        r.success=false;r.reason=error.what();
    }
    return finish();
}

Result initialize(const Input &in, const Options &o, StaticInitializer *fallback, const Input *chronological_window) {
    auto dynamic = initializeDynamic(in, o);
    if (dynamic.success || !o.enabled || !o.static_fallback || !fallback ||
        (dynamic.stage == "input" && dynamic.reason != "window_span_outside_bounds"))
        return dynamic;

    const auto start = Clock::now();
    auto candidate = fallback->initialize(chronological_window ? *chronological_window : in, o);
    const double elapsed = milliseconds(start);
    const std::string dynamic_rejection = dynamic.stage + "/" + dynamic.reason;
    const std::string static_status = candidate.reason;
    const double static_seed_time = candidate.static_seed_time;
    const int static_valid_depths = candidate.valid_depths;
    const double total = dynamic.total_ms + elapsed;
    if (candidate.success) {
        dynamic = std::move(candidate);
        dynamic.seed_ms = elapsed;
    }
    dynamic.dynamic_rejection = dynamic_rejection;
    dynamic.static_status = static_status;
    dynamic.static_seed_time = static_seed_time;
    dynamic.static_valid_depths = static_valid_depths;
    dynamic.static_ms = elapsed;
    dynamic.total_ms = total;
    return dynamic;
}
} // namespace structureless
