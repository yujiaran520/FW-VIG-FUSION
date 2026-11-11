#pragma once
// GPL-3.0: residuals ported from BurhanMuhyiddin's pinned Structureless VI-BA.
// Upstream reference + attribution: third_party/structureless_vi_ba/.
// Replace inconsistent log-pose analytical Jacobians/Plus with true autodiff
// ambient derivatives and the standard Eigen quaternion manifold. State order
// stays VINS [v,ba,bg]; IMU residual/covariance order is upstream [R,V,P,BG,BA].
#include "structureless_initialization.h"
#include "../factor/integration_base.h"
#include <ceres/ceres.h>
#include <ceres/rotation.h>

namespace structureless {
using M15 = Eigen::Matrix<double,15,15>;
struct ThirdpartyEpipolarFactor {
    Eigen::Vector3d first,second,lever;
    Eigen::Quaterniond extrinsic;
    double weight;
    template<class T> bool operator()(const T *pi,const T *qi,const T *pj,const T *qj,T *residual) const {
        const Eigen::Map<const Eigen::Matrix<T,3,1>> p1(pi),p2(pj);
        const Eigen::Map<const Eigen::Quaternion<T>> q1(qi),q2(qj);
        const Eigen::Matrix<T,3,1> t=p1+q1*lever.cast<T>()-p2-q2*lever.cast<T>();
        // Upstream returned zero without filling Jacobians. A collapsed baseline
        // is invalid geometry, not a perfect observation.
        if(t.squaredNorm()<T(1e-16))return false;
        const Eigen::Matrix<T,3,1> b=q1*(extrinsic.cast<T>()*first.cast<T>());
        const Eigen::Matrix<T,3,1> a=q2*(extrinsic.cast<T>()*second.cast<T>());
        residual[0]=T(weight)*a.dot(t.cross(b))/t.norm();
        return true;
    }
};

struct ThirdpartyImuFactor {
    double dt;
    Eigen::Vector3d dp,dv,ba,bg,gravity;
    Eigen::Quaterniond dq;
    Eigen::Matrix3d jpba,jpbg,jqbg,jvba,jvbg;
    M15 whitening;
    explicit ThirdpartyImuFactor(const IntegrationBase &pre,double g):dt(pre.sum_dt),dp(pre.delta_p),dv(pre.delta_v),
        ba(pre.linearized_ba),bg(pre.linearized_bg),gravity(0.,0.,g),dq(pre.delta_q),
        jpba(pre.jacobian.block<3,3>(O_P,O_BA)),jpbg(pre.jacobian.block<3,3>(O_P,O_BG)),
        jqbg(pre.jacobian.block<3,3>(O_R,O_BG)),jvba(pre.jacobian.block<3,3>(O_V,O_BA)),
        jvbg(pre.jacobian.block<3,3>(O_V,O_BG)) {
        // Correct permutation, including off-diagonal covariance blocks. Keep
        // VINS calibrated per-axis noise/density semantics; no imported scalar
        // covariance or undocumented bias scaling from the standalone driver.
        const int index[15]={3,4,5,6,7,8,0,1,2,12,13,14,9,10,11};
        M15 covariance;
        for(int i=0;i<15;++i)for(int j=0;j<15;++j)
            covariance(i,j)=.5*(pre.covariance(index[i],index[j])+pre.covariance(index[j],index[i]));
        Eigen::LLT<M15> llt(covariance);
        if(llt.info()!=Eigen::Success)throw std::runtime_error("non_positive_imu_covariance");
        whitening=llt.matrixL().solve(M15::Identity());
        if(!whitening.allFinite())throw std::runtime_error("nonfinite_imu_whitening");
    }
    template<class T> bool operator()(const T *pi,const T *qi,const T *si,const T *pj,const T *qj,const T *sj,T *residual) const {
        using V3=Eigen::Matrix<T,3,1>;
        const Eigen::Map<const V3> p1(pi),p2(pj),v1(si),v2(sj),a1(si+3),a2(sj+3),b1(si+6),b2(sj+6);
        const Eigen::Map<const Eigen::Quaternion<T>> q1(qi),q2(qj);
        const V3 da=a1-ba.cast<T>(),db=b1-bg.cast<T>(),correction=jqbg.cast<T>()*db;
        T delta_data[4];ceres::AngleAxisToQuaternion(correction.data(),delta_data);
        const Eigen::Quaternion<T> delta=dq.cast<T>()*Eigen::Quaternion<T>(delta_data[0],delta_data[1],delta_data[2],delta_data[3]);
        const Eigen::Quaternion<T> error=delta.conjugate()*q1.conjugate()*q2;
        const T error_data[4]={error.w(),error.x(),error.y(),error.z()};
        Eigen::Matrix<T,15,1> raw;
        ceres::QuaternionToAngleAxis(error_data,raw.data()); // exact SO(3) Log, not old 2*vec
        raw.template segment<3>(3)=q1.conjugate()*(v2-v1+gravity.cast<T>()*T(dt))-
            (dv.cast<T>()+jvba.cast<T>()*da+jvbg.cast<T>()*db);
        raw.template segment<3>(6)=q1.conjugate()*(p2-p1-v1*T(dt)+gravity.cast<T>()*T(.5*dt*dt))-
            (dp.cast<T>()+jpba.cast<T>()*da+jpbg.cast<T>()*db);
        raw.template segment<3>(9)=b2-b1;
        raw.template segment<3>(12)=a2-a1;
        Eigen::Map<Eigen::Matrix<T,15,1>> output(residual);output=whitening.cast<T>()*raw;
        return true;
    }
};

// Fix ONLY first-pose world yaw. Roll/pitch remain observable variables under
// fixed gravity; fixing the complete first quaternion would change the model.
struct FixedYawQuaternionPlus {
    double yaw;
    template<class T> bool operator()(const T *x,const T *delta,T *output) const {
        using std::atan;using std::atan2;using std::sqrt;using std::sin;using std::cos;
        const Eigen::Map<const Eigen::Quaternion<T>> q(x);
        const Eigen::Matrix<T,3,3> r=q.toRotationMatrix();
        const T roll=atan2(r(2,1),r(2,2))+delta[0];
        // Retract in tan(pitch), not bounded Euler increments. Ceres also calls
        // Plus(x,-gradient), which may be arbitrarily large even at an excellent
        // initial solution; rejecting that diagnostic step aborts the solve.
        // This smooth chart stays in (-pi/2,pi/2), preserves Plus(x,0)=x,
        // and has a full-rank two-column local derivative away from the poles.
        const T pitch=atan(-r(2,0)/sqrt(r(0,0)*r(0,0)+r(1,0)*r(1,0))+delta[1]);
        const Eigen::Quaternion<T> z(cos(T(yaw/2)),T(0),T(0),sin(T(yaw/2)));
        const Eigen::Quaternion<T> y(cos(pitch/T(2)),T(0),sin(pitch/T(2)),T(0));
        const Eigen::Quaternion<T> a(cos(roll/T(2)),sin(roll/T(2)),T(0),T(0));
        Eigen::Map<Eigen::Quaternion<T>> out(output);out=z*y*a;
        if(out.coeffs().dot(q.coeffs())<T(0))out.coeffs()=-out.coeffs();
        return true;
    }
};
} // namespace structureless
