#pragma once

#include <fw_ukf/core/measurement.h>
#include <fw_ukf/core/ukf.h>

class FwUkfFilter {
 public:
  FwUkfFilter(double alpha, double beta, double kappa);

  ~FwUkfFilter() = default;

  void reset();

  void processMeasurement(const Measurement& measurement);

  void predict(double deltaT);

  void setInitialCovariance(
      const Eigen::Matrix<double, STATE_SIZE, STATE_SIZE>& P);

  void setProcessNoise(const Eigen::Matrix<double, STATE_SIZE, STATE_SIZE>& Q);

  Eigen::Matrix<double, STATE_SIZE, 1>& getState();

  Eigen::Matrix<double, STATE_SIZE, STATE_SIZE>& getCovariance();

  bool isInitialized();

  double getLastMeasurementTime();

 protected:
  Eigen::Matrix<double, STATE_SIZE, 1> stateTransitionFunction(
      const Eigen::Matrix<double, STATE_SIZE, 1>& x, double deltaT);

  void setupProcessModel();

  void setupMeasurementModels();

  Ukf<STATE_SIZE> filter_;

  bool isInitialized_;
  double lastMeasurementTime_;

  Eigen::Matrix<double, STATE_SIZE, STATE_SIZE> initialP_;

  MeasurementModel<VIO_SIZE, STATE_SIZE> vioModel_;
  MeasurementModel<VPS_SIZE, STATE_SIZE> vpsModel_;
  MeasurementModel<2, STATE_SIZE> velocityModel_;
};
