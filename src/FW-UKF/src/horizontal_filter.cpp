#include "fw_ukf/node/horizontal_filter.h"

FwUkfFilter::FwUkfFilter(double alpha, double beta, double kappa)
    : filter_(alpha, beta, kappa,
              std::bind(&FwUkfFilter::stateTransitionFunction, this,
                        std::placeholders::_1, std::placeholders::_2)),
      isInitialized_(false),
      lastMeasurementTime_(0.0) {
  setupProcessModel();
  setupMeasurementModels();

  Eigen::Matrix<double, STATE_SIZE, STATE_SIZE> Q;
  Q.setZero();
  Q.diagonal() << 0.01, 0.01, 0.1, 0.1;
  filter_.setProcessNoise(Q);
  initialP_.setIdentity();
  initialP_ *= 1e-9;

  reset();
}

void FwUkfFilter::reset() {
  filter_.setCovariance(initialP_);
  filter_.setState(Eigen::Matrix<double, STATE_SIZE, 1>::Zero());

  lastMeasurementTime_ = 0.0;
  isInitialized_ = false;
}

void FwUkfFilter::predict(double deltaT) { filter_.predict(deltaT); }

void FwUkfFilter::processMeasurement(const Measurement& measurement) {
  if (measurement.type == MeasurementTypeBootstrap) {
    filter_.setState(measurement.measurement);
    if (measurement.covariance.rows() == STATE_SIZE &&
        measurement.covariance.cols() == STATE_SIZE) {
      filter_.setCovariance(measurement.covariance);
    } else {
      filter_.setCovariance(initialP_);
    }
    isInitialized_ = true;
    lastMeasurementTime_ = measurement.time;
    return;
  }

  if (!isInitialized_) {
    return;
  }

  const double deltaT = measurement.time - lastMeasurementTime_;

  if (deltaT < 0.0 || !std::isfinite(deltaT)) {
    return;
  }

  filter_.predict(deltaT);

  if (measurement.type == MeasurementTypeVio) {
    Eigen::Matrix<double, VIO_SIZE, 1> z = measurement.measurement;
    Eigen::Matrix<double, VIO_SIZE, VIO_SIZE> R = measurement.covariance;
    filter_.update(z, R, vioModel_);
  } else if (measurement.type == MeasurementTypeVps) {
    Eigen::Matrix<double, VPS_SIZE, 1> z = measurement.measurement;
    Eigen::Matrix<double, VPS_SIZE, VPS_SIZE> R = measurement.covariance;
    filter_.update(z, R, vpsModel_);
  } else if (measurement.type == MeasurementTypeVioVelocity) {
    Eigen::Vector2d z = measurement.measurement;
    Eigen::Matrix2d R = measurement.covariance;
    filter_.update(z, R, velocityModel_);
  }

  lastMeasurementTime_ = measurement.time;
}

Eigen::Matrix<double, STATE_SIZE, 1> FwUkfFilter::stateTransitionFunction(
    const Eigen::Matrix<double, STATE_SIZE, 1> &x, double deltaT) {
  Eigen::Matrix<double, STATE_SIZE, 1> newState;
  newState(StateX) = x(StateX) + x(StateVx) * deltaT;
  newState(StateY) = x(StateY) + x(StateVy) * deltaT;
  newState(StateVx) = x(StateVx);
  newState(StateVy) = x(StateVy);
  return newState;
}

void FwUkfFilter::setupProcessModel() {
  filter_.setDifferenceFunction(
      [](const Eigen::Matrix<double, STATE_SIZE, 1> &a,
         const Eigen::Matrix<double, STATE_SIZE, 1> &b)
          -> Eigen::Matrix<double, STATE_SIZE, 1> { return a - b; });

  filter_.setMeanFunction(
      [](const Eigen::Matrix<double, STATE_SIZE, STATE_SIZE * 2 + 1> &sigmaPoints,
         const Eigen::Matrix<double, STATE_SIZE * 2 + 1, 1> &weights)
          -> Eigen::Matrix<double, STATE_SIZE, 1> {
        Eigen::Matrix<double, STATE_SIZE, 1> mean;
        mean.setZero();
        for (int i = 0; i < sigmaPoints.cols(); i++) {
          mean += sigmaPoints.col(i) * weights(i);
        }
        return mean;
      });
}

void FwUkfFilter::setupMeasurementModels() {
  velocityModel_.measurementFn =
      [](const Eigen::Matrix<double, STATE_SIZE, 1>& state) -> Eigen::Vector2d {
        return state.segment<2>(StateVx);
      };
  vioModel_.measurementFn =
      [](const Eigen::Matrix<double, STATE_SIZE, 1> &state)
      -> Eigen::Matrix<double, VIO_SIZE, 1> {
    return state;
  };

  vpsModel_.measurementFn =
      [](const Eigen::Matrix<double, STATE_SIZE, 1> &state)
      -> Eigen::Matrix<double, VPS_SIZE, 1> {
    return state.head<VPS_SIZE>();
  };
}

void FwUkfFilter::setInitialCovariance(
    const Eigen::Matrix<double, STATE_SIZE, STATE_SIZE> &P) {
  initialP_ = P;
  reset();
}

void FwUkfFilter::setProcessNoise(
    const Eigen::Matrix<double, STATE_SIZE, STATE_SIZE> &Q) {
  filter_.setProcessNoise(Q);
}

Eigen::Matrix<double, STATE_SIZE, 1> &FwUkfFilter::getState() {
  return filter_.getState();
}

Eigen::Matrix<double, STATE_SIZE, STATE_SIZE> &FwUkfFilter::getCovariance() {
  return filter_.getCovariance();
}

bool FwUkfFilter::isInitialized() { return isInitialized_; }

double FwUkfFilter::getLastMeasurementTime() { return lastMeasurementTime_; }
