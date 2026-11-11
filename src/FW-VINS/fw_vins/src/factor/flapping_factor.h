#pragma once
#include "flapping_model.h"
#include <ceres/ceres.h>

namespace flapping {
inline V12 coefficientPriorStd(const Profile &p) {
    V12 s;
    for(int a=0;a<6;++a) {
        const int o=a<3 ? a : a+3;
        // Stationary prior scale, not a hard amplitude bound or a noise calibration.
        s[o]=s[o+3]=std::max(1e-5, options.nuisance_fraction*p.amplitude[a]*p.confidence);
        if(p.frequency<=0.) s[o]=s[o+3]=1e-5;
    }
    return s;
}
template<typename T> Eigen::Quaternion<T> expT(const Eigen::Matrix<T,3,1> &v) {
    const T n2=v.squaredNorm();
    if(n2<T(1e-12)) return Eigen::Quaternion<T>(T(1)-n2/T(8),v[0]/T(2),v[1]/T(2),v[2]/T(2)).normalized();
    const T n=ceres::sqrt(n2),s=ceres::sin(n/T(2))/n;
    return Eigen::Quaternion<T>(ceres::cos(n/T(2)),s*v[0],s*v[1],s*v[2]);
}
template<typename T> Eigen::Matrix<T,3,1> logT(Eigen::Quaternion<T> q) {
    if(q.w()<T(0))q.coeffs()*=T(-1);
    const T n2=q.vec().squaredNorm();
    if(n2<T(1e-12))return T(2)*q.vec();
    const T n=ceres::sqrt(n2);
    return (T(2)*ceres::atan2(n,q.w())/n)*q.vec();
}

struct MotionResidual {
    std::shared_ptr<Preintegration> pre;
    V6 biasStd;
    template<typename T> bool operator()(T const*const*p,T*r) const {
        using V3T=Eigen::Matrix<T,3,1>;
        const T dt=T(pre->duration());
        const Eigen::Map<const V3T> pi(p[0]),pj(p[3]);
        const Eigen::Quaternion<T> qi=Eigen::Map<const Eigen::Quaternion<T>>(p[0]+3).normalized();
        const Eigen::Quaternion<T> qj=Eigen::Map<const Eigen::Quaternion<T>>(p[3]+3).normalized();
        Eigen::Matrix<T,18,1> delta;
        delta.template head<3>()=Eigen::Map<const V3T>(p[1]+3)-pre->ba.cast<T>();
        delta.template segment<3>(3)=Eigen::Map<const V3T>(p[1]+6)-pre->bg.cast<T>();
        delta.template tail<12>()=Eigen::Map<const Eigen::Matrix<T,12,1>>(p[2])-pre->z.cast<T>();
        Eigen::Matrix<T,9,1> corr=pre->jacobian.cast<T>()*delta;
        for(size_t b=0;b<pre->explicit_samples.size();++b)
            corr+=pre->sample_jacobians[b].cast<T>()*(Eigen::Map<const Eigen::Matrix<T,6,1>>(p[6+b])-pre->sample_linearization_points[b].cast<T>());
        const V3T dp=pre->dp.cast<T>()+corr.template head<3>();
        const V3T dv=pre->dv.cast<T>()+corr.template tail<3>();
        const Eigen::Quaternion<T> dq=pre->dq.cast<T>()*expT<T>(corr.template segment<3>(3));
        const Eigen::Map<const V3T> vi(p[1]),vj(p[4]);
        const V3T g=gravityVector.cast<T>();
        Eigen::Matrix<T,9,1> motion;
        motion.template head<3>()=qi.conjugate()*(pj-pi-dt*vi+T(.5)*dt*dt*g)-dp;
        motion.template segment<3>(3)=logT<T>(dq.conjugate()*qi.conjugate()*qj);
        motion.template tail<3>()=qi.conjugate()*(vj-vi+dt*g)-dv;
        Eigen::Map<Eigen::Matrix<T,9,1>> mr(r);mr=pre->sqrt_info.cast<T>()*motion;
        for(int a=0;a<6;++a)r[9+a]=(p[4][3+a]-p[1][3+a])/T(std::max(1e-8,biasStd[a]*std::sqrt(pre->duration())));
        const Eigen::Matrix<T,12,1> dz=Eigen::Map<const Eigen::Matrix<T,12,1>>(p[5])-coefficientTransition(pre->profile.frequency,pre->duration()).cast<T>()*Eigen::Map<const Eigen::Matrix<T,12,1>>(p[2]);
        for(int a=0;a<12;++a)r[15+a]=dz[a]/T(processStd[a]);
        return true;
    }
    Eigen::Vector3d gravityVector;
    V12 processStd;
};

// VINS PoseLocalParameterization exposes a pseudo ambient Jacobian [I6;0].
// Convert true autodiff ambient derivatives to right-tangent derivatives before
// passing them to Ceres and the existing marginalizer (both expect this convention).
class MotionFactor final:public ceres::CostFunction {
public:
    MotionFactor(std::shared_ptr<Preintegration> pre,const V6&bw,const Eigen::Vector3d&g,const V12&sigma) {
        auto*functor=new MotionResidual{pre,bw,g,(sigma*std::sqrt(-std::expm1(-2.*pre->duration()/options.observer_window_s))).eval()};
        inner_.reset(new ceres::DynamicAutoDiffCostFunction<MotionResidual,4>(functor));
        for(int s:{7,9,12,7,9,12})inner_->AddParameterBlock(s);
        for(size_t i=0;i<pre->explicit_samples.size();++i)inner_->AddParameterBlock(6);
        inner_->SetNumResiduals(27);
        *mutable_parameter_block_sizes()=inner_->parameter_block_sizes();set_num_residuals(27);
    }
    bool Evaluate(double const*const*p,double*r,double**j)const override {
        if(!inner_->Evaluate(p,r,j))return false;
        if(j)for(int b:{0,3})if(j[b]) {
            Eigen::Map<Eigen::Matrix<double,27,7,Eigen::RowMajor>> a(j[b]);
            Eigen::Quaterniond q=Eigen::Map<const Eigen::Quaterniond>(p[b]+3);
            Eigen::Matrix<double,4,3> lift;
            lift.topRows<3>()=.5*(q.w()*Eigen::Matrix3d::Identity()+skew(q.vec()));
            lift.bottomRows<1>()=-.5*q.vec().transpose();
            const Eigen::Matrix<double,27,3> local=a.rightCols<4>()*lift;
            a.middleCols<3>(3)=local;a.col(6).setZero();
        }
        return true;
    }
private:
    std::unique_ptr<ceres::DynamicAutoDiffCostFunction<MotionResidual,4>>inner_;
};

class SamplePrior final:public ceres::SizedCostFunction<12,6> {
public:
    explicit SamplePrior(std::shared_ptr<Raw> sample):sample_(std::move(sample)){}
    bool Evaluate(double const*const*p,double*r,double**j)const override {
        if(j&&j[0])std::fill(j[0],j[0]+72,0.);
        for(int a=0;a<6;++a) {
            const double measurement=std::sqrt(sample_->variance[a]);
            const bool clipped=sample_->clipped[a]!=0;
            const double scale=clipped ? options.clipping_excess_prior_scale*options.clipping_limits[a] : measurement;
            r[a]=p[0][a]/scale;r[6+a]=0.;
            if(j&&j[0])j[0][6*a+a]=1./scale;
            if(clipped) {
                // output-before-noise=L+sign*e; signed event has Phi(e/sigma).
                const double x=p[0][a]/measurement,lp=logPhi(x);
                r[6+a]=std::sqrt(std::max(0.,-2.*lp));
                if(j&&j[0]&&r[6+a]>1e-12)
                    j[0][6*(6+a)+a]=-std::exp(-.5*x*x-.9189385332046727-lp)/(measurement*r[6+a]);
            }
        }
        return true;
    }
private:std::shared_ptr<Raw>sample_;
};
struct CoefficientPrior {
    V12 sigma;
    template<typename T>bool operator()(const T*z,T*r)const {for(int a=0;a<12;++a)r[a]=z[a]/T(sigma[a]);return true;}
};

struct LocalMotionInformation {
    M9 normal = M9::Zero(), effective = M9::Zero();
    Eigen::Matrix<double,9,1> retained = Eigen::Matrix<double,9,1>::Zero();
    bool valid = false;
};
// A single-interval local proxy, NOT the full graph's marginal state information.
// Conditions on endpoint biases; uses stationary coefficient prior and local GN
// curvature of the sample prior. Cross-window AR(1)/marginal/visual information is absent.
inline LocalMotionInformation localMotionInformation(const Preintegration &pre, const V12 &coefficientStd) {
    LocalMotionInformation result;
    result.normal = result.effective = pre.covariance;
    for(size_t i=0;i<pre.explicit_samples.size();++i) {
        const auto &raw=pre.explicit_samples[i];
        const auto &j=pre.sample_jacobians[i];
        result.normal.noalias()+=j*raw->variance.asDiagonal()*j.transpose();
        double residual[12], jacobian[72];
        const double *parameters[]={raw->latent_correction};double *jacobians[]={jacobian};
        SamplePrior(raw).Evaluate(parameters,residual,jacobians);
        V6 variance;
        for(int axis=0;axis<6;++axis) {
            const double a=jacobian[6*axis+axis],b=jacobian[6*(6+axis)+axis];
            variance[axis]=1./std::max(1e-30,a*a+b*b);
        }
        result.effective.noalias()+=j*variance.asDiagonal()*j.transpose();
    }
    const auto jc=pre.jacobian.rightCols<12>();
    result.effective.noalias()+=jc*coefficientStd.array().square().matrix().asDiagonal()*jc.transpose();
    Eigen::GeneralizedSelfAdjointEigenSolver<M9> solver(result.effective,result.normal);
    if(solver.info()!=Eigen::Success || !solver.eigenvalues().allFinite() || solver.eigenvalues().minCoeff()<=0.)return result;
    // Increasing order of retained information fraction; may exceed one for a strong prior.
    for(int i=0;i<9;++i)result.retained[i]=1./solver.eigenvalues()[8-i];
    result.valid=true;return result;
}
} // namespace flapping
