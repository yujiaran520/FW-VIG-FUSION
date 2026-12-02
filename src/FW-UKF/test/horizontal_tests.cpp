#include <fw_ukf/node/horizontal_filter.h>
#include <gtest/gtest.h>
#include <queue>

TEST(HorizontalFusion, ReorderByAcquisitionNanosecondsAndPreferVioAtSameStamp) {
  std::priority_queue<MeasurementPtr, std::vector<MeasurementPtr>, MeasurementTimeOrder> queue;
  auto vps = std::make_shared<Measurement>(VPS_SIZE);
  vps->type = MeasurementTypeVps;
  vps->stamp_ns = 1700000000000000001LL;
  auto same_stamp = std::make_shared<Measurement>(2);
  same_stamp->type = MeasurementTypeVioVelocity;
  same_stamp->stamp_ns = vps->stamp_ns;
  auto future_vio = std::make_shared<Measurement>(2);
  future_vio->type = MeasurementTypeVioVelocity;
  future_vio->stamp_ns = vps->stamp_ns + 1;
  queue.push(future_vio);
  queue.push(vps);
  queue.push(same_stamp);
  EXPECT_EQ(queue.top(), same_stamp);
  queue.pop();
  EXPECT_EQ(queue.top(), vps);
  queue.pop();
  EXPECT_EQ(queue.top(), future_vio);
}

static Measurement bootstrap(double time = 1.0) {
  Measurement z(STATE_SIZE);
  z.type = MeasurementTypeBootstrap;
  z.time = time;
  z.measurement << 0, 0, 1, 0;
  z.covariance.setIdentity();
  return z;
}

TEST(HorizontalFusion, ConstantVelocity) {
  FwUkfFilter fusion(1, 2, 0);
  fusion.processMeasurement(bootstrap());
  fusion.predict(0.5);
  EXPECT_NEAR(fusion.getState()(StateX), 0.5, 1e-9);
  EXPECT_NEAR(fusion.getState()(StateVx), 1.0, 1e-9);
}

TEST(HorizontalFusion, LateObservationDoesNotReverseTime) {
  FwUkfFilter fusion(1, 2, 0);
  fusion.processMeasurement(bootstrap());
  Measurement z(2);
  z.type = MeasurementTypeVps;
  z.time = 0.5;
  z.measurement << 100, 100;
  z.covariance.setIdentity();
  fusion.processMeasurement(z);
  EXPECT_DOUBLE_EQ(fusion.getLastMeasurementTime(), 1.0);
  EXPECT_NEAR(fusion.getState()(StateX), 0, 1e-9);
}

TEST(HorizontalFusion, VelocityOnlyDoesNotPullBackAbsolutePosition) {
  FwUkfFilter fusion(1, 2, 0);
  auto boot = bootstrap();
  boot.measurement << 100, 200, 1, 0;
  fusion.processMeasurement(boot);
  for (int i = 1; i <= 100; ++i) {
    Measurement z(2);
    z.type = MeasurementTypeVioVelocity;
    z.time = 1 + 0.05 * i;
    z.measurement << 1, 0;
    z.covariance = Eigen::Matrix2d::Identity() * 0.1;
    fusion.processMeasurement(z);
  }
  EXPECT_NEAR(fusion.getState()(StateX), 105, 1e-7);
  EXPECT_NEAR(fusion.getState()(StateY), 200, 1e-7);
}

TEST(HorizontalFusion, MeasurementIncludesProcessNoise) {
  FwUkfFilter fusion(1, 2, 0);
  auto boot = bootstrap();
  boot.measurement.setZero();
  fusion.processMeasurement(boot);
  fusion.setProcessNoise(Eigen::Matrix4d::Identity());
  Measurement z(2);
  z.type = MeasurementTypeVps;
  z.time = 2;
  z.measurement << 3, 0;
  z.covariance.setIdentity();
  fusion.processMeasurement(z);
  // Predicted Pxx=1(position)+1(velocity)+1(process)=3, Kxx=3/4.
  EXPECT_NEAR(fusion.getState()(StateX), 2.25, 1e-8);
  EXPECT_TRUE(fusion.getCovariance().allFinite());
  EXPECT_EQ(fusion.getCovariance().llt().info(), Eigen::Success);
}
