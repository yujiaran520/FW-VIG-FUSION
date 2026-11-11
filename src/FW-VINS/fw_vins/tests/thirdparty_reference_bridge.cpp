#include "thirdparty_reference_bridge.h"
#include "factor/epipolar_contraint_factor.h"
#include "factor/imuIntegFactor.h"

ThirdpartyReferenceOutput thirdpartyReference(const ThirdpartyReferenceInput &in) {
    vio::IMUPreintegrated pre;
    pre.sum_dt_=in.dt;pre.dR_=Sophus::SO3d(in.delta_rotation);pre.dV_=in.dv;pre.dP_=in.dp;
    pre.JRg_=in.jrbg;pre.JVa_=in.jvba;pre.JVg_=in.jvbg;pre.JPa_=in.jpba;pre.JPg_=in.jpbg;
    pre.bias_=vio::IMUBias(in.bg,in.ba);pre.Cov_=in.covariance;
    vio::ImuIntegFactor imu(&pre);
    double a[9],b[9];
    for(int k=0;k<3;++k) {
        a[k]=in.speed_i[k];b[k]=in.speed_j[k];
        a[k+3]=in.speed_i[k+6];b[k+3]=in.speed_j[k+6];
        a[k+6]=in.speed_i[k+3];b[k+6]=in.speed_j[k+3];
    }
    const double *states[]={in.pose_i.data(),a,in.pose_j.data(),b};
    Eigen::Matrix<double,15,1> residual;imu.Evaluate(states,residual.data(),nullptr);
    vio::EpipolarConstraintFactor visual(in.ray_i,in.ray_j,in.extrinsic,in.lever);
    const double *poses[]={in.pose_i.data(),in.pose_j.data()};ThirdpartyReferenceOutput result;
    visual.Evaluate(poses,&result.visual,nullptr);
    result.imu_unwhitened=imu.sqrt_info_.triangularView<Eigen::Upper>().solve(residual);
    result.imu_squared_norm=residual.squaredNorm();return result;
}
