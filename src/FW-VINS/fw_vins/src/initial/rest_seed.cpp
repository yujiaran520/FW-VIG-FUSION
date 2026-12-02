#include "structureless_internal.h"
#include <algorithm>
#include <cmath>

namespace structureless {
namespace {
using Vec = Eigen::Vector3d;
using Quat = Eigen::Quaterniond;

// Time-weighted trapezoidal statistics of raw IMU samples in one half-window.
struct Stats {
    double dt=0., acc2=0., gyr2=0.;
    Vec acc=Vec::Zero(), gyr=Vec::Zero();
    void add(double h,const Vec &a,const Vec &w) {
        dt+=h; acc+=h*a; gyr+=h*w;
        acc2+=h*a.squaredNorm(); gyr2+=h*w.squaredNorm();
    }
    double accStd() const {return std::sqrt(std::max(0.,acc2/dt-(acc/dt).squaredNorm()));}
    double gyrStd() const {return std::sqrt(std::max(0.,gyr2/dt-(gyr/dt).squaredNorm()));}
};

// Use maximum excursion, not endpoint displacement: a vibrating track may return
// to its first pixel. In the moving half, compensate camera rotation first.
double medianExcursion(const Input &in,int first,int last,const std::vector<State> *states,int &count) {
    std::vector<double> pixels;
    for(const auto &tr:in.tracks) {
        int start=-1,end=-1;
        Vec anchor=Vec::Zero();
        double peak=0.;
        for(const auto &ob:tr.observations) {
            if(ob.frame<first || ob.frame>last)continue;
            if(start<0){start=ob.frame;anchor=ob.point;}
            end=ob.frame;
            Vec pred=anchor;
            if(states)pred=in.camera_rotation.transpose()*((*states)[end].rotation().conjugate()*
                           ((*states)[start].rotation()*(in.camera_rotation*anchor)));
            const double px=pred.z()<=1e-6?1e6:
                in.focal_length*(ob.point.head<2>()-pred.head<2>()/pred.z()).norm();
            peak=std::max(peak,px);
        }
        if(start>=0 && end>start && in.times[end]-in.times[start]>=.5*(in.times[last]-in.times[first]))
            pixels.push_back(peak);
    }
    count=static_cast<int>(pixels.size());
    if(!count)return 0.;
    auto mid=pixels.begin()+count/2;
    std::nth_element(pixels.begin(),mid,pixels.end());
    return *mid;
}
} // namespace

// The caller has checked all observation indices, sample intervals and calibration.
bool tryRestSeed(const Input &in,const Options &o,Result &r) {
    const int last=static_cast<int>(in.times.size())-1;
    const double mid=.5*(in.times.front()+in.times.back());
    int split=1;
    for(int k=2;k<last;++k)
        if(std::abs(in.times[k]-mid)<std::abs(in.times[split]-mid))split=k;
    const double quiet=in.times[split]-in.times.front();
    if(quiet<.35 || quiet>1.5 || in.times.back()-in.times[split]<.25)return fail(r,"rest_span");

    Stats old,now;
    for(int k=0;k<last;++k) {
        auto &s=k<split?old:now;
        const auto &p=*in.intervals[k];
        Vec a=p.linearized_acc,w=p.linearized_gyr;
        for(size_t j=0;j<p.dt_buf.size();++j) {
            const double h=p.dt_buf[j];
            if(h>.065)return fail(r,"imu_gap");
            s.add(h/2,a,w);a=p.acc_buf[j];w=p.gyr_buf[j];s.add(h/2,a,w);
        }
    }
    int tracks=0;
    const double old_px=medianExcursion(in,0,split,nullptr,tracks);
    if(tracks<15)return fail(r,"few_old_tracks");
    if(old_px>o.rest_max_motion_px)return fail(r,"old_visual_motion");
    const Vec mean=old.acc/old.dt,bg=old.gyr/old.dt;
    if(old.accStd()>o.rest_max_acc_std || old.gyrStd()>o.rest_max_gyr_std ||
       bg.norm()>.12 || std::abs(mean.norm()-in.gravity_norm)>.55)return fail(r,"old_imu_not_quiet");
    if(now.accStd()<o.rest_min_excitation && (now.acc/now.dt-mean).norm()<o.rest_min_excitation)
        return fail(r,"no_new_imu_excitation");

    // A single static attitude constrains only the accelerometer bias along gravity.
    const Vec ba=mean-mean.normalized()*in.gravity_norm;
    Quat q=Quat::FromTwoVectors(mean,Vec::UnitZ());
    r.gravity=Vec::UnitZ()*in.gravity_norm;
    Vec x=Vec::Zero(),v=Vec::Zero();
    r.states.resize(last+1);
    for(int k=0;k<=last;++k) {
        if(k>split) {
            const auto &p=*in.intervals[k-1];
            Vec a=p.linearized_acc,w=p.linearized_gyr;
            for(size_t j=0;j<p.dt_buf.size();++j) {
                const double h=p.dt_buf[j];
                const Vec angle=(.5*(w+p.gyr_buf[j])-bg)*h;
                Quat next=q;
                if(angle.norm()>1e-12)next=(q*Quat(Eigen::AngleAxisd(angle.norm(),angle.normalized()))).normalized();
                const Vec f=.5*(q*(a-ba)+next*(p.acc_buf[j]-ba))-r.gravity;
                x+=h*v+.5*h*h*f;v+=h*f;q=next;a=p.acc_buf[j];w=p.gyr_buf[j];
            }
        }
        State &s=r.states[k];
        Eigen::Map<Vec>(s.p.data())=x;Eigen::Map<Quat>(s.q.data())=q;
        Eigen::Map<Vec>(s.sb.data())=v;Eigen::Map<Vec>(s.sb.data()+3)=ba;Eigen::Map<Vec>(s.sb.data()+6)=bg;
    }
    const double px=medianExcursion(in,split,last,&r.states,tracks);
    if(tracks<15 || px<o.rest_min_parallax_px)return fail(r,"no_translational_parallax");
    if(x.norm()<o.rest_min_baseline_m)return fail(r,"short_metric_baseline");
    if(!validateHandoff(in,o,r))return false;
    r.seed_solved=true;r.success=true;r.stage="static_accepted";r.reason=r.stage;
    r.gyro_bias=bg;r.tracks=tracks;
    return true;
}
} // namespace structureless
