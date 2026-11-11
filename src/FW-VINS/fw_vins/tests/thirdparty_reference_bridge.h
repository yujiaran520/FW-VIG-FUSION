#pragma once
// Test-only boundary: no upstream legacy types leak into VINS headers.
#include <Eigen/Geometry>
#include <array>
struct ThirdpartyReferenceInput {
    std::array<double,6> pose_i,pose_j; // SO(3) log, world position
    std::array<double,9> speed_i,speed_j; // VINS v,ba,bg; bridge converts
    Eigen::Vector3d ray_i,ray_j,lever,dp,dv,ba,bg;
    Eigen::Matrix3d extrinsic,delta_rotation,jrbg,jvba,jvbg,jpba,jpbg;
    Eigen::Matrix<double,15,15> covariance; // upstream R,V,P,BG,BA
    double dt;
};
struct ThirdpartyReferenceOutput {
    double visual,imu_squared_norm;
    Eigen::Matrix<double,15,1> imu_unwhitened;
};
ThirdpartyReferenceOutput thirdpartyReference(const ThirdpartyReferenceInput &input);
