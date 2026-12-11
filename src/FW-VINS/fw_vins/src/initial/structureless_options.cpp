#include "structureless_initialization.h"
#include <cmath>
#include <stdexcept>
#include <set>

namespace structureless {
Options options;
void Options::validate() const {
    const double values[] = {min_span_s,max_span_s,min_parallax_px,min_baseline_m,pixel_sigma,
        solver_time_s,huber_sigma,min_condition_ratio,max_visual_rms,max_imu_rms,
        min_depth_fraction,max_speed_mps,max_acc_bias,max_gyr_bias,max_acc_bias_step,max_gyr_bias_step,
        function_tolerance,gradient_tolerance,parameter_tolerance,static_window_s,static_max_disparity_px,
        static_accel_std_thresh,static_seed_max_age_s};
    for(double value:values)if(!std::isfinite(value) || value<=0.)
        throw std::runtime_error("structureless initialization parameters must be finite and positive");
    if(max_span_s<min_span_s || min_condition_ratio>=1. || min_depth_fraction>1. ||
       min_tracks<3 || min_pair_tracks<3 || min_pair_tracks>min_tracks ||
        (drt_mode!=0 && drt_mode!=1) ||
        iterations<1 || iterations>1000 || static_min_tracks<3 ||
       relinearizations<1 || relinearizations>10)
        throw std::runtime_error("invalid structureless initialization range/dependency");
}
void readOptions(const cv::FileStorage &fs) {
    Options o;
    const std::set<std::string> names={"structureless_initialization","structureless_init_refine",
        "structureless_init_diagnostics","structureless_init_reject_clipped_imu","structureless_init_min_tracks",
         "structureless_init_min_pair_tracks","structureless_init_drt_mode","structureless_init_min_span_s",
        "structureless_init_max_span_s","structureless_init_min_parallax_px","structureless_init_min_baseline_m",
        "structureless_init_pixel_sigma",
        "structureless_init_solver_time_s","structureless_init_iterations","structureless_init_relinearizations",
        "structureless_init_huber_sigma","structureless_init_min_condition_ratio","structureless_init_max_visual_rms",
        "structureless_init_max_imu_rms","structureless_init_min_depth_fraction","structureless_init_max_speed_mps",
        "structureless_init_max_acc_bias","structureless_init_max_gyr_bias","structureless_init_max_acc_bias_step",
         "structureless_init_max_gyr_bias_step","structureless_init_function_tolerance",
         "structureless_init_gradient_tolerance","structureless_init_parameter_tolerance",
          "structureless_init_static_fallback","structureless_init_static_window_s",
          "structureless_init_static_max_disparity_px","structureless_init_static_accel_std_thresh",
          "structureless_init_static_seed_max_age_s","structureless_init_static_min_tracks",
          "structureless_init_rest_first"};
    std::set<std::string> seen;
    for(auto it=fs.root().begin();it!=fs.root().end();++it) {
        const std::string name=(*it).name();
        if(name.find("structureless_")==0 && (!names.count(name) || !seen.insert(name).second))
            throw std::runtime_error("unknown or duplicate structureless option: "+name);
    }
    auto scalar=[&](const char *name,double fallback) {
        const auto node=fs[name];
        if(node.empty())return fallback;
        if(!node.isInt() && !node.isReal())throw std::runtime_error(std::string(name)+" must be numeric");
        const double value=static_cast<double>(node);
        if(!std::isfinite(value))throw std::runtime_error(std::string(name)+" must be finite");
        return value;
    };
    auto integer=[&](const char *name,int fallback) {
        double value=scalar(name,fallback);
        if(value!=std::floor(value) || value<0 || value>100000)
            throw std::runtime_error(std::string(name)+" must be an integer in [0,100000]");
        return static_cast<int>(value);
    };
    auto flag=[&](const char *name,bool fallback) {
        int value=integer(name,fallback);
        if(value>1)throw std::runtime_error(std::string(name)+" must be 0 or 1");
        return value==1;
    };
    o.enabled=flag("structureless_initialization",o.enabled);
    if(flag("structureless_init_rest_first",false))
        throw std::runtime_error("structureless_init_rest_first was removed; use structureless_init_static_fallback "
                                 "for the new dynamic-first policy");
    // Old configurations that explicitly selected dynamic-only retain that policy.
    o.static_fallback=flag("structureless_init_static_fallback",
                           fs["structureless_init_rest_first"].empty() && o.static_fallback);
    o.refine=flag("structureless_init_refine",o.refine);
    o.diagnostics=flag("structureless_init_diagnostics",o.diagnostics);
    o.reject_clipped_imu=flag("structureless_init_reject_clipped_imu",o.reject_clipped_imu);
#define READ_INT(field) o.field=integer("structureless_init_" #field,o.field)
#define READ_SCALAR(field) o.field=scalar("structureless_init_" #field,o.field)
    READ_INT(min_tracks); READ_INT(min_pair_tracks); READ_INT(drt_mode);
    READ_INT(iterations); READ_INT(relinearizations);
    READ_SCALAR(min_span_s); READ_SCALAR(max_span_s); READ_SCALAR(min_parallax_px);
    READ_SCALAR(min_baseline_m); READ_SCALAR(pixel_sigma);
    READ_SCALAR(solver_time_s); READ_SCALAR(huber_sigma); READ_SCALAR(min_condition_ratio);
    READ_SCALAR(max_visual_rms); READ_SCALAR(max_imu_rms); READ_SCALAR(min_depth_fraction);
    READ_SCALAR(max_speed_mps); READ_SCALAR(max_acc_bias); READ_SCALAR(max_gyr_bias);
    READ_SCALAR(max_acc_bias_step); READ_SCALAR(max_gyr_bias_step);
    READ_SCALAR(function_tolerance); READ_SCALAR(gradient_tolerance); READ_SCALAR(parameter_tolerance);
    READ_SCALAR(static_window_s); READ_SCALAR(static_max_disparity_px); READ_SCALAR(static_accel_std_thresh);
    READ_SCALAR(static_seed_max_age_s); READ_INT(static_min_tracks);
#undef READ_INT
#undef READ_SCALAR
    o.validate(); options=o;
}
} // namespace structureless
