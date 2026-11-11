#include "structureless_internal.h"
#include "drt_seed_bridge.h"
#include "../estimator/parameters.h"
#include <cmath>

namespace structureless {
bool seed(const Input &in,const Options &o,Preintegrations &pre,Result &r) {
    r.stage=seedBackend(o);const auto begin=Clock::now();
    int eligible=0;
    std::vector<int> adjacent(in.times.size()-1,0);
    drt_seed_core::Window window;window.times=in.times;
    window.tightly_coupled=o.drt_mode==1;
    window.camera_rotation=in.camera_rotation;window.camera_translation=in.camera_translation;window.gravity_norm=in.gravity_norm;
    // Original calibration accepts scalar noise. The selected original seed
    // uses unweighted alignment; these covariance values do not weight its solve.
    // The third-party BA port uses the complete configured per-axis VINS covariance.
    window.acc_noise=ACC_N.x();window.gyr_noise=GYR_N.x();window.acc_walk=ACC_W.x();window.gyr_walk=GYR_W.x();
    for(const auto &track:in.tracks) {
        if(track.observations.size()>=3)++eligible;
        for(size_t k=0;k<track.observations.size();++k) {
            const auto &obs=track.observations[k];window.observations.push_back({track.id,obs.frame,obs.point});
            if(k && obs.frame==track.observations[k-1].frame+1)++adjacent[obs.frame-1];
        }
    }
    r.tracks=eligible;
    if(eligible<o.min_tracks)return fail(r,"insufficient_upstream_tracks");
    for(int count:adjacent)if(count<o.min_pair_tracks)return fail(r,"insufficient_adjacent_matches");
    for(const auto &p:pre) {
        std::vector<drt_seed_core::Sample> samples;
        Eigen::Vector3d acc=p->linearized_acc,gyr=p->linearized_gyr;
        for(size_t k=0;k<p->dt_buf.size();++k) {
            samples.push_back({p->dt_buf[k],.5*(acc+p->acc_buf[k]),.5*(gyr+p->gyr_buf[k])});
            acc=p->acc_buf[k];gyr=p->gyr_buf[k];
        }
        window.intervals.push_back(std::move(samples));
    }
    const auto candidate=drt_seed_core::solve(window);r.seed_ms=milliseconds(begin);r.gyro_passes=1;
    if(!candidate.solved)return fail(r,candidate.reason);
    const size_t n=in.times.size();
    if(candidate.positions.size()!=n || candidate.rotations.size()!=n || candidate.velocities.size()!=n ||
       !candidate.gravity.allFinite() || !std::isfinite(candidate.gravity.norm()) || candidate.gravity.norm()<=0. ||
       !candidate.ba.allFinite() || !candidate.bg.allFinite())return fail(r,"invalid_upstream_candidate");
    std::vector<State> states;
    for(size_t k=0;k<n;++k) {
        const auto &rotation=candidate.rotations[k];
        if(!candidate.positions[k].allFinite() || !candidate.velocities[k].allFinite() || !rotation.allFinite() ||
           (rotation.transpose()*rotation-Eigen::Matrix3d::Identity()).norm()>1e-6 || std::abs(rotation.determinant()-1.)>1e-6)
            return fail(r,"invalid_upstream_candidate");
        State s;Eigen::Map<Eigen::Vector3d>(s.p.data())=candidate.positions[k];
        Eigen::Map<Eigen::Quaterniond>(s.q.data())=Eigen::Quaterniond(rotation).normalized();
        Eigen::Map<Eigen::Vector3d>(s.sb.data())=candidate.velocities[k];
        Eigen::Map<Eigen::Vector3d>(s.sb.data()+3)=candidate.ba;
        Eigen::Map<Eigen::Vector3d>(s.sb.data()+6)=candidate.bg;states.push_back(s);
    }
    r.states=std::move(states);r.gravity=candidate.gravity;r.gyro_bias=candidate.bg;r.gyro_step=candidate.bg.norm();
    r.seed_gravity_input_norm=r.gravity.norm();
    r.seed_gravity_projection_mps2=std::abs(r.seed_gravity_input_norm-in.gravity_norm);
    // Preserve original direction and expose the nominal-magnitude projection.
    // Raw original output remains available through the upstream audit adapter.
    r.gravity*=in.gravity_norm/r.seed_gravity_input_norm;
    for(size_t k=0;k<pre.size();++k)pre[k]->repropagate(r.states[k].ba(),r.states[k].bg());
    return true;
}
}
