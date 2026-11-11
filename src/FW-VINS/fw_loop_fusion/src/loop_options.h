#pragma once
#include <opencv2/core.hpp>
#include <string>

namespace loop_closure {
struct Options {
    bool enabled=true, diagnostics=false, gpu_brief=false, gpu_matching=false;
    std::string vocabulary_file, brief_pattern_file, vins_topic_prefix="/fw_vins_estimator";
    int skip_first_keyframes=10, skip_keyframes=0, query_results=4, temporal_exclusion=50;
    int min_keyframe_index=50, fast_threshold=20, hamming_threshold=80, min_matches=25;
    int pnp_iterations=100, solver_iterations=5;
    double skip_distance_m=0., best_score=.05, secondary_score=.015;
    double pnp_reprojection_threshold=10./460., pnp_confidence=.99;
    double max_yaw_deg=30., max_translation_m=20.;
    double optimization_interval_s=2., solver_time_s=0., graph_huber_delta=.1;
    void validate() const;
};
extern Options options;
Options readOptions(const cv::FileStorage &settings);
std::string resolveFile(const std::string &configured,const std::string &config_file,const std::string &fallback);
}
