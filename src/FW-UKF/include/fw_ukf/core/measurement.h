#pragma once

#include <eigen3/Eigen/Dense>
#include <memory>

// 4D horizontal state: local meters (x, y, vx, vy).
enum State {
  StateX = 0,
  StateY,
  StateVx,
  StateVy
};
const int STATE_SIZE = 4;

// VIO observes position + velocity in the local frame (4D)
const int VIO_SIZE = 4;

const int VPS_SIZE = 2;

enum MeasurementType {
  MeasurementTypeNone = 0,
  MeasurementTypeVio,
  MeasurementTypeVps,
  MeasurementTypeVioVelocity,
  MeasurementTypeBootstrap
};

struct Measurement {
  MeasurementType type;
  Eigen::VectorXd measurement;
  Eigen::MatrixXd covariance;
  double time;
  explicit Measurement(size_t size)
      : type(MeasurementTypeNone), measurement(size), covariance(size, size), time(0.0) {}

};

using MeasurementPtr = std::shared_ptr<Measurement>;

struct MeasurementTimeOrder {
  bool operator()(const MeasurementPtr& a, const MeasurementPtr& b) const {
    return a->time > b->time;
  }
};
