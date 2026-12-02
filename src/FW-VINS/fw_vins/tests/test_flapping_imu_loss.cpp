#include "../src/estimator/backend_options.h"
#include "../src/estimator/estimator.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>

// Exercise the actual graph builders. Only the endpoint bias transition is
// nonzero (four standard deviations); a motion-only loss would miss it.
void checkLoss(bool enabled, LossType type, double expectedCost, double expectedMarginalNorm)
{
    backend_options.loss_enabled = enabled;
    backend_options.imu_loss.type = type;
    backend_options.imu_loss.scale = 1.;
    FwVinsEstimator estimator;
    estimator.setParameter();
    estimator.frame_count = 1;
    auto first = std::make_shared<flapping::Raw>();
    first->boundary = true;
    auto last = std::make_shared<flapping::Raw>();
    last->time = 1.;
    auto pre = std::make_shared<flapping::Preintegration>(flapping::endpoint(first), flapping::Profile{},
        Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero(), flapping::V12::Zero());
    pre->append(flapping::endpoint(last));
    estimator.flappingPreintegrations[1] = pre;
    for (int i = 0; i <= 1; ++i) {
        std::fill_n(estimator.para_Pose[i], SIZE_POSE, 0.);
        estimator.para_Pose[i][6] = 1.;
        std::fill_n(estimator.para_SpeedBias[i], SIZE_SPEEDBIAS, 0.);
    }
    estimator.para_SpeedBias[1][3] = 4.;
    estimator.prepareFlapping();

    ceres::Problem::Options options;
    options.loss_function_ownership = ceres::DO_NOT_TAKE_OWNERSHIP;
    ceres::Problem problem(options);
    estimator.addFlappingFactors(problem);
    double cost;
    if (!problem.Evaluate({}, &cost, nullptr, nullptr, nullptr) || std::abs(cost - expectedCost) > 1e-9)
        throw std::runtime_error("Unexpected sliding-window cost for the flapping IMU block");

    const bool expectLoss = enabled && type != LossType::None;
    std::vector<ceres::ResidualBlockId> blocks;
    problem.GetResidualBlocks(&blocks);
    for (auto id : blocks) {
        const bool motion = dynamic_cast<const flapping::MotionFactor*>(problem.GetCostFunctionForResidualBlock(id));
        if ((problem.GetLossFunctionForResidualBlock(id) != nullptr) != (motion && expectLoss))
            throw std::runtime_error("Unexpected loss on a sliding-window factor");
    }

    MarginalizationInfo info;
    estimator.marginalizeFlapping(&info);
    int motionBlocks = 0;
    for (auto *block : info.factors) {
        block->Evaluate();
        const bool motion = dynamic_cast<const flapping::MotionFactor*>(block->cost_function);
        if ((block->loss_function != nullptr) != (motion && expectLoss))
            throw std::runtime_error("Unexpected loss on a marginalization factor");
        if (motion) {
            ++motionBlocks;
            if (!block->residuals.allFinite() || std::abs(block->residuals.norm() - expectedMarginalNorm) > 1e-9)
                throw std::runtime_error("Unexpected robust linearization of the flapping IMU block");
        }
    }
    if (motionBlocks != 1 || info.factors.size() != 3 || blocks.size() != 3)
        throw std::runtime_error("Expected one motion block, one shared sample prior and one coefficient prior");
}

int main()
{
    USE_IMU = 1;
    G.setZero();
    ACC_W.setOnes();
    GYR_W.setOnes();
    flapping::options.enabled = true;
    checkLoss(false, LossType::Huber, 8., 4.);
    checkLoss(true, LossType::None, 8., 4.);
    // Huber(1): cost = 4 - 0.5; marginalizer multiplies r by sqrt(1/4).
    checkLoss(true, LossType::Huber, 3.5, 2.);
}
