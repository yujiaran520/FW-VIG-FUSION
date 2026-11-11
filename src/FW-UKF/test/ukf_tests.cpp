#include <fw_ukf/core/ukf.h>
#include <gtest/gtest.h>

namespace {
Eigen::Matrix4d transition(double dt) {
  Eigen::Matrix4d F=Eigen::Matrix4d::Identity();
  F(0,2)=F(1,3)=dt;
  return F;
}

Ukf<4> filter() {
  return Ukf<4>(0.1,2.,0.,[](const Eigen::Vector4d& x,double dt) -> Eigen::Vector4d {
    return transition(dt)*x;
  });
}
}

TEST(UkfTests, PredictionUsesNoisePerUnitTime) {
  auto ukf=filter();
  Eigen::Vector4d expected(0.,0.,0.3,0.3);
  Eigen::Matrix4d covariance=Eigen::Matrix4d::Identity()*0.0001;
  Eigen::Matrix4d Q=Eigen::Vector4d(0.1,0.1,0.01,0.01).asDiagonal();
  ukf.setState(expected);ukf.setCovariance(covariance);ukf.setProcessNoise(Q);
  for(int i=0;i<3;++i) {
    const double dt=0.1;
    const auto F=transition(dt);
    expected=(F*expected).eval();
    covariance=(F*covariance*F.transpose()+Q*dt).eval();
    ukf.predict(dt);
    EXPECT_TRUE(ukf.getState().isApprox(expected,1e-10));
    EXPECT_TRUE(ukf.getCovariance().isApprox(covariance,1e-10));
  }
}

TEST(UkfTests, LinearUpdateMatchesKalmanReference) {
  auto ukf=filter();
  const Eigen::Vector4d x(1.,2.,0.3,0.4);
  const Eigen::Matrix4d P=Eigen::Matrix4d::Identity()*0.1;
  const Eigen::Matrix4d Q=Eigen::Matrix4d::Identity()*0.01;
  ukf.setState(x);ukf.setCovariance(P);ukf.setProcessNoise(Q);
  const double dt=0.1;
  const auto F=transition(dt);
  const Eigen::Vector4d predicted=F*x;
  const Eigen::Matrix4d prior=F*P*F.transpose()+Q*dt;
  Eigen::Matrix<double,2,4> H=Eigen::Matrix<double,2,4>::Zero();
  H(0,2)=H(1,3)=1.;
  Eigen::Vector2d z(0.6,0.4);
  Eigen::Matrix2d R=Eigen::Matrix2d::Identity()*0.01;
  const Eigen::Matrix2d S=H*prior*H.transpose()+R;
  const Eigen::Matrix<double,4,2> K=S.ldlt().solve(H*prior).transpose();
  const Eigen::Vector4d expected=predicted+K*(z-H*predicted);
  const Eigen::Matrix4d covariance=prior-K*S*K.transpose();
  MeasurementModel<2,4> model;
  model.measurementFn=[H](const Eigen::Vector4d& state) -> Eigen::Vector2d {return H*state;};
  ukf.predict(dt);ukf.update(z,R,model);
  EXPECT_TRUE(ukf.getState().isApprox(expected,1e-10));
  EXPECT_TRUE(ukf.getCovariance().isApprox(covariance,1e-9));
}

TEST(UkfTests, ZeroTimeDoesNotInjectProcessNoise) {
  auto ukf=filter();
  const Eigen::Vector4d x(1.,2.,3.,4.);
  const Eigen::Matrix4d P=Eigen::Matrix4d::Identity();
  ukf.setState(x);ukf.setCovariance(P);
  ukf.setProcessNoise(Eigen::Matrix4d::Identity()*10.);
  ukf.predict(0.);
  EXPECT_TRUE(ukf.getState().isApprox(x,1e-10));
  EXPECT_TRUE(ukf.getCovariance().isApprox(P,1e-10));
}
