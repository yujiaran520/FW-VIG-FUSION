#pragma once
#include "structureless_initialization.h"
#include "../factor/integration_base.h"
#include <memory>
#include <chrono>

namespace structureless {
using Preintegrations=std::vector<std::unique_ptr<IntegrationBase>>;
using Clock=std::chrono::steady_clock;
inline double milliseconds(Clock::time_point start) {
    return std::chrono::duration<double,std::milli>(Clock::now()-start).count();
}
inline Eigen::Matrix3d crossMatrix(const Eigen::Vector3d &v) {
    Eigen::Matrix3d m; m<<0.,-v.z(),v.y(),v.z(),0.,-v.x(),-v.y(),v.x(),0.; return m;
}
inline bool fail(Result &r,const std::string &reason) { r.reason=reason; return false; }
double columnCondition(Eigen::MatrixXd matrix);
bool tryRestSeed(const Input &input,const Options &o,Result &candidate);
bool seed(const Input &input,const Options &o,Preintegrations &pre,Result &r);
bool refine(const Input &input,const Options &o,Preintegrations &pre,Result &r);
bool validateHandoff(const Input &input,const Options &o,Result &r);
} // namespace structureless
