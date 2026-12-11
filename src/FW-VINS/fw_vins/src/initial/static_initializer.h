#pragma once

#include "structureless_initialization.h"
#include "../factor/integration_base.h"
#include <deque>
#include <memory>

namespace structureless {

// Chronological frames are retained independently of the keyframes the VIO window marginalizes.
class StaticInitializer {
public:
    using Features = std::map<int, Eigen::Vector2d>;

    void addFrame(double time, Features features, const IntegrationBase *interval, const Options &o);
    void reset();
    Result initialize(const Input &input, const Options &o);

private:
    struct Frame {
        double time;
        Features features;
        std::unique_ptr<IntegrationBase> interval; // Previous chronological image to this image.
    };

    bool findStationaryAnchor(const Input &input, const Options &o, Result &r);
    std::deque<Frame> frames_;
    double stationary_start_ = std::numeric_limits<double>::quiet_NaN();
    double anchor_time_ = std::numeric_limits<double>::quiet_NaN();
    State anchor_;
};

} // namespace structureless
