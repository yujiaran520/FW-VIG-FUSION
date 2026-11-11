#include "flapping_model.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace flapping {
Options options;
constexpr double pi = 3.14159265358979323846;
void Options::validate() const {
    auto require = [](bool valid, const char *message) {
        if (!valid) throw std::runtime_error(message);
    };
    require(std::isfinite(frequency_hz) && frequency_hz >= 0., "flapping_frequency_hz must be finite and nonnegative (0 = automatic)");
    require(std::isfinite(observer_window_s) && observer_window_s >= 1. && observer_window_s <= 10., "flapping_observer_window_s must be in [1,10] seconds");
    require(std::isfinite(min_frequency_hz) && std::isfinite(max_frequency_hz) && min_frequency_hz > 0. && max_frequency_hz > min_frequency_hz, "flapping frequency search requires 0 < min < max (Hz)");
    require(frequency_hz == 0. || (frequency_hz >= min_frequency_hz && frequency_hz <= max_frequency_hz), "flapping_frequency_hz must be 0 or inside the configured frequency search interval");
    require(std::isfinite(nuisance_fraction) && nuisance_fraction >= 0. && nuisance_fraction <= .25, "flapping_nuisance_fraction must be in [0,0.25]");
    require(std::isfinite(clipping_excess_prior_scale) && clipping_excess_prior_scale > 0., "imu_clipping_excess_prior_scale must be finite and positive");
    require(clipping_limits.allFinite() && (clipping_limits.array() >= 0.).all(), "imu_clipping_limits must be finite and nonnegative (0 = unknown/disabled)");
}
Eigen::Matrix3d skew(const Eigen::Vector3d &v) {
    Eigen::Matrix3d a;
    a << 0.,-v.z(),v.y(),v.z(),0.,-v.x(),-v.y(),v.x(),0.;
    return a;
}
Eigen::Quaterniond exp(const Eigen::Vector3d &v) {
    const double n = v.norm();
    if (n < 1e-8) return Eigen::Quaterniond(1.,v.x()/2.,v.y()/2.,v.z()/2.).normalized();
    return Eigen::Quaterniond(Eigen::AngleAxisd(n,v/n));
}
Eigen::Vector3d log(const Eigen::Quaterniond &qin) {
    Eigen::Quaterniond q = qin.normalized();
    if (q.w() < 0.) q.coeffs() *= -1.;
    const double n = q.vec().norm();
    return n < 1e-9 ? (2.*q.vec()).eval() : (2.*std::atan2(n,q.w())/n*q.vec()).eval();
}
Eigen::Matrix3d rightJacobian(const Eigen::Vector3d &v) {
    const double n = v.norm();
    const Eigen::Matrix3d a = skew(v);
    if (n < 1e-5) return Eigen::Matrix3d::Identity() - a/2. + a*a/6.;
    return Eigen::Matrix3d::Identity() - (1.-std::cos(n))/(n*n)*a + (n-std::sin(n))/(n*n*n)*a*a;
}
double logPhi(double x) {
    if (x > -10.) return std::log(0.5*std::erfc(-x/std::sqrt(2.)));
    const double inv = 1./(x*x);
    return -0.5*x*x-std::log(-x)-0.5*std::log(2.*pi)+std::log(1.-inv+3.*inv*inv-15.*inv*inv*inv);
}
V6 Endpoint::measured() const {
    V6 y = V6::Zero();
    for (int i=0;i<2;++i) if (raw[i]) y += weight[i]*raw[i]->value;
    return y;
}
Endpoint endpoint(const std::shared_ptr<Raw> &raw) {
    Endpoint e; e.time=raw->time; e.raw[0]=raw; return e;
}
Endpoint interpolate(const std::shared_ptr<Raw> &l, const std::shared_ptr<Raw> &r, double t) {
    if (!l || !r || !(l->time<=t && t<=r->time)) throw std::runtime_error("IMU boundary is not bracketed");
    l->boundary=r->boundary=true;
    if (t==l->time) return endpoint(l);
    if (t==r->time) return endpoint(r);
    Endpoint e; e.time=t; e.raw={{l,r}};
    const double w=(t-l->time)/(r->time-l->time); e.weight={{1.-w,w}};
    return e;
}
void Observer::reset() { history_.clear(); profile_=Profile(); last_update_=last_time_=-1.; stable_=0; candidate_=0.;range_valid_.fill(true); }
std::shared_ptr<Raw> Observer::observe(double t,const V6 &v,const V6 &n,bool density) {
    if (!std::isfinite(t) || !v.allFinite() || (last_time_>=0. && t<=last_time_)) return {};
    auto r=std::make_shared<Raw>(); r->time=t; r->value=v;
    const double dt=last_time_>=0. ? t-last_time_ : 0.;
    if (dt>0. && dt<0.1) profile_.period=profile_.period==0. ? dt : 0.98*profile_.period+0.02*dt;
    // No measured period for the first sample: use a 1 s startup convention.
    // It is not a density calibration; subsequent samples use the observed period.
    const double period=profile_.period>0. ? profile_.period : 1.;
    r->variance=n.array().square().matrix()/(density ? period : 1.);
    for (int a=0;a<6;++a) {
        if (options.clipping_limits[a]<=0. || !range_valid_[a]) continue;
        // Numeric tolerance only, not a 98%-of-range heuristic.
        const double tol=std::max(1e-7,options.clipping_limits[a]*1e-5);
        if(std::abs(v[a])>options.clipping_limits[a]+tol) {
            range_valid_[a]=false;++profile_.range_conflicts;continue;
        }
        if (std::abs(v[a]-options.clipping_limits[a])<=tol) r->clipped[a]=1;
        else if (std::abs(v[a]+options.clipping_limits[a])<=tol) r->clipped[a]=-1;
        // Conflicting limits disable future clipping classification on this axis.
    }
    last_time_=t; history_.push_back(r);
    while (history_.size()>512 || (!history_.empty() && t-history_.front()->time>options.observer_window_s)) history_.pop_front();
    return r;
}
void Observer::update() {
    if (history_.size()<32) return;
    const double end=history_.back()->time;
    if (last_update_>=0. && end-last_update_<1.) return;
    last_update_=end;
    const double span=end-history_.front()->time;
    if (span<0.8 || profile_.period<=0.) return;
    std::vector<std::shared_ptr<Raw>> points;
    const size_t stride=std::max<size_t>(1,history_.size()/256);
    for (size_t i=0;i<history_.size();i+=stride) points.push_back(history_[i]);
    const int count=points.size();
    Eigen::MatrixXd detrended(count,6);
    V6 mean=V6::Zero(), slope=V6::Zero(); double st=0.,st2=0.;
    for (const auto &r:points) { const double t=r->time-end; mean+=r->value; slope+=t*r->value; st+=t; st2+=t*t; }
    slope=(slope-mean*st/count)/(st2-st*st/count);
    mean=(mean-slope*st)/count;
    V6 power=V6::Zero();
    for (int i=0;i<count;++i) { detrended.row(i)=(points[i]->value-mean-slope*(points[i]->time-end)).transpose(); power+=detrended.row(i).transpose().array().square().matrix(); }
    power/=count;
    // Normalize axes to prevent units or one high-amplitude channel choosing the peak.
    const double hi=std::min(options.max_frequency_hz,0.35/profile_.period);
    if (hi<=options.min_frequency_hz) return;
    if(options.frequency_hz>hi) {profile_.frequency=0.;profile_.confidence=0.;return;}
    const int bins=64;
    std::vector<double> scores(bins);
    std::vector<V6> amps(bins,V6::Zero());
    int best=0;
    for (int b=0;b<bins;++b) {
        const double f=options.frequency_hz>0. ? options.frequency_hz : options.min_frequency_hz+(hi-options.min_frequency_hz)*b/(bins-1);
        Eigen::VectorXd cs(count),sn(count);
        for(int i=0;i<count;++i) { const double ph=2.*pi*f*(points[i]->time-end); cs[i]=std::cos(ph); sn[i]=std::sin(ph); }
        for(int a=0;a<6;++a) {
            double cc=0.,ss=0.,sc=0.,yc=0.,ys=0.; int used=0;
            for(int i=0;i<count;++i) if(!points[i]->clipped[a]) { cc+=cs[i]*cs[i];ss+=sn[i]*sn[i];sc+=cs[i]*sn[i];yc+=cs[i]*detrended(i,a);ys+=sn[i]*detrended(i,a);++used; }
            const double det=cc*ss-sc*sc;
            if(used<count/2 || det<1e-8) continue;
            const double c=(ss*yc-sc*ys)/det,d=(cc*ys-sc*yc)/det;
            amps[b][a]=std::hypot(c,d);
            if(power[a]>4.*points.back()->variance[a]) scores[b]+=std::min(1.,0.5*amps[b][a]*amps[b][a]/power[a]);
        }
        if(scores[b]>scores[best]) best=b;
        if(options.frequency_hz>0.) break;
    }
    const double f=options.frequency_hz>0. ? options.frequency_hz : options.min_frequency_hz+(hi-options.min_frequency_hz)*best/(bins-1);
    auto sorted=scores; std::sort(sorted.begin(),sorted.end());
    // A configured frequency skips temporal peak locking, but the signal-power gate below remains.
    // This score is a heuristic confidence indicator, not a calibrated probability.
    const double confidence=options.frequency_hz>0. ? 1. : std::min(1.,scores[best]/(6.*std::max(0.02,sorted[bins/2])));
    if(confidence<0.6 || scores[best]<0.5) {
        stable_=0;profile_.confidence*=0.5;
        if(profile_.confidence<0.1)profile_.frequency=0.;
        return;
    }
    stable_=std::abs(candidate_-f)<std::max(1./span,0.15*f) ? stable_+1 : 1;
    candidate_=f;
    if(options.frequency_hz==0. && stable_<3) return;
    profile_.frequency=f; profile_.confidence=confidence;
    profile_.amplitude=amps[best].cwiseMin((2.*power.cwiseSqrt()).eval());
}
Eigen::Matrix<double,6,12> basis(double f,double t) {
    Eigen::Matrix<double,6,12> d=Eigen::Matrix<double,6,12>::Zero();
    if(f<=0.) return d;
    const double c=std::cos(2.*pi*f*t),s=std::sin(2.*pi*f*t);
    d.block<3,3>(0,0)=c*Eigen::Matrix3d::Identity();d.block<3,3>(0,3)=s*Eigen::Matrix3d::Identity();
    d.block<3,3>(3,6)=c*Eigen::Matrix3d::Identity();d.block<3,3>(3,9)=s*Eigen::Matrix3d::Identity();return d;
}
Eigen::Matrix<double,12,12> transition(double f,double t) {
    Eigen::Matrix<double,12,12> m=Eigen::Matrix<double,12,12>::Identity();
    const double c=std::cos(2.*pi*f*t),s=std::sin(2.*pi*f*t);
    for(int o:{0,6}) {m.block<3,3>(o,o)=c*Eigen::Matrix3d::Identity();m.block<3,3>(o,o+3)=s*Eigen::Matrix3d::Identity();m.block<3,3>(o+3,o)=-s*Eigen::Matrix3d::Identity();m.block<3,3>(o+3,o+3)=c*Eigen::Matrix3d::Identity();}return m;
}
Eigen::Matrix<double,12,12> coefficientTransition(double f,double t) {
    return std::exp(-t/options.observer_window_s)*transition(f,t);
}
Preintegration::Preintegration(const Endpoint &e,const Profile &p,const Eigen::Vector3d &a,const Eigen::Vector3d &g,const V12 &coeff):profile(p),ba(a),bg(g),z(coeff) {
    if(options.nuisance_fraction==0.)profile.frequency=0.;
    samples.push_back(e);
}
void Preintegration::append(const Endpoint &e) {if(e.time>samples.back().time){samples.push_back(e);dirty=true;}}
void Preintegration::rebuild(const Eigen::Vector3d &a,const Eigen::Vector3d &g,const V12 &coeff) {ba=a;bg=g;z=coeff;dirty=true;linearize();}
V6 Preintegration::input(const Endpoint &e,const V12 &coeff) const {
    V6 y=V6::Zero();
    for(int i=0;i<2;++i) if(e.raw[i]) {
        V6 x=e.raw[i]->value;
        for(int a=0;a<6;++a) if(e.raw[i]->clipped[a]) {
            const int sign=e.raw[i]->clipped[a];x[a]+=sign*e.raw[i]->latent_correction[a];
        } else x[a]-=e.raw[i]->latent_correction[a];
        y+=e.weight[i]*x;
    }
    y.head<3>()-=ba;y.tail<3>()-=bg;
    // Interpolate the corrected raw inputs, not a harmonic evaluated at an invented timestamp.
    for(int i=0;i<2;++i) if(e.raw[i]) y-=e.weight[i]*basis(profile.frequency,e.raw[i]->time-samples.front().time)*coeff;
    return y;
}
int Preintegration::clippedAxes() const {int n=0;for(const auto&r:clipped)for(int a:r->clipped)n+=(a!=0);return n;}
void Preintegration::linearize() {
    if(!dirty)return;
    dirty=false;valid=false; dp.setZero();dv.setZero();dq.setIdentity();jacobian.setZero();
    covariance.setZero();explicit_samples.clear();sample_jacobians.clear();sample_linearization_points.clear();clipped.clear();
    std::vector<std::shared_ptr<Raw>> raw;
    for(const auto&e:samples)for(const auto&r:e.raw)if(r && std::find(raw.begin(),raw.end(),r)==raw.end())raw.push_back(r);
    Eigen::MatrixXd jn=Eigen::MatrixXd::Zero(9,6*raw.size());
    auto derivatives=[&](const Endpoint&e,Eigen::Matrix<double,6,18>&jl,Eigen::MatrixXd&noise) {
        jl.setZero();noise.setZero(6,6*raw.size());
        jl.block<6,6>(0,0)=-Eigen::Matrix<double,6,6>::Identity();
        for(int q=0;q<2;++q)if(e.raw[q]) {
            const auto&r=e.raw[q];const double w=e.weight[q];
            jl.block<6,12>(0,6)-=w*basis(profile.frequency,r->time-samples.front().time);
            const int index=std::find(raw.begin(),raw.end(),r)-raw.begin();
            for(int a=0;a<6;++a) noise(a,6*index+a)=r->clipped[a] ? w*r->clipped[a] : -w;
        }
    };
    for(size_t k=1;k<samples.size();++k) {
        const double h=samples[k].time-samples[k-1].time;
        if(!(h>0.) || !std::isfinite(h))throw std::runtime_error("non-positive flapping preintegration step");
        const V6 u0=input(samples[k-1],z),u1=input(samples[k],z);
        const Eigen::Vector3d w=0.5*(u0.tail<3>()+u1.tail<3>()),theta=h*w;
        const Eigen::Matrix3d r0=dq.toRotationMatrix();
        const Eigen::Quaterniond q1=(dq*exp(theta)).normalized();const Eigen::Matrix3d r1=q1.toRotationMatrix();
        const Eigen::Matrix3d e=exp(-theta).toRotationMatrix(),kk=h*rightJacobian(theta);
        const Eigen::Matrix3d uu=-0.5*(r0*skew(u0.head<3>())+r1*skew(u1.head<3>())*e);
        const Eigen::Matrix3d ll=-0.5*r1*skew(u1.head<3>())*kk;
        M9 f=M9::Identity();f.block<3,3>(0,3)=0.5*h*h*uu;f.block<3,3>(0,6)=h*Eigen::Matrix3d::Identity();f.block<3,3>(3,3)=e;f.block<3,3>(6,3)=h*uu;
        Eigen::Matrix<double,9,6> g0=Eigen::Matrix<double,9,6>::Zero(),g1=g0;
        g0.block<3,3>(0,0)=0.25*h*h*r0;g1.block<3,3>(0,0)=0.25*h*h*r1;
        g0.block<3,3>(6,0)=0.5*h*r0;g1.block<3,3>(6,0)=0.5*h*r1;
        for(auto*g:{&g0,&g1}) {g->block<3,3>(0,3)=0.25*h*h*ll;g->block<3,3>(3,3)=0.5*kk;g->block<3,3>(6,3)=0.5*h*ll;}
        Eigen::Matrix<double,6,18>a0,a1;Eigen::MatrixXd n0,n1;
        derivatives(samples[k-1],a0,n0);derivatives(samples[k],a1,n1);
        jacobian=(f*jacobian+g0*a0+g1*a1).eval();
        jn=(f*jn+g0*n0+g1*n1).eval();
        const Eigen::Vector3d a=0.5*(r0*u0.head<3>()+r1*u1.head<3>());
        dp+=h*dv+0.5*h*h*a;dv+=h*a;dq=q1;
    }
    for(size_t i=0;i<raw.size();++i) {
        const auto&r=raw[i];const Eigen::Matrix<double,9,6> j=jn.middleCols<6>(6*i);
        if((options.shared_boundary_samples && r->boundary) || std::any_of(r->clipped.begin(),r->clipped.end(),[](int s){return s!=0;})) {
            explicit_samples.push_back(r);sample_jacobians.push_back(j);sample_linearization_points.push_back(Eigen::Map<const V6>(r->latent_correction));
        }
        else covariance.noalias()+=j*r->variance.asDiagonal()*j.transpose();
        if(std::any_of(r->clipped.begin(),r->clipped.end(),[](int s){return s!=0;}))clipped.push_back(r);
    }
    if(duration()<=0.)return;
    // Numerical equality-constraint/whitening regularization, NOT calibrated noise.
    // This is needed for singular conditional covariances (e.g. all inputs explicit).
    // The constants below are not separately recorded in the runtime diagnostics.
    const double t=duration();
    covariance.diagonal().head<3>().array()+=1e-12*t*t;
    covariance.diagonal().segment<3>(3).array()+=1e-12*t;
    covariance.diagonal().tail<3>().array()+=1e-10*t;
    Eigen::LLT<M9> llt(covariance);
    if(llt.info()!=Eigen::Success)throw std::runtime_error("flapping conditional covariance is not positive definite");
    sqrt_info=llt.matrixL().solve(M9::Identity());valid=true;
}
} // namespace flapping
