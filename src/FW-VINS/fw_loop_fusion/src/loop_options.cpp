#include "loop_options.h"
#include <cmath>
#include <fstream>
#include <set>
#include <stdexcept>

namespace loop_closure {
Options options;
void Options::validate() const {
    for(double value:{skip_distance_m,best_score,secondary_score,pnp_reprojection_threshold,pnp_confidence,
                      max_yaw_deg,max_translation_m,optimization_interval_s,solver_time_s,graph_huber_delta})
        if(!std::isfinite(value))throw std::runtime_error("loop parameters must be finite");
    if(skip_first_keyframes<0 || skip_keyframes<0 || skip_first_keyframes>100000 || skip_keyframes>100000 ||
       query_results<2 || query_results>100 || temporal_exclusion<0 || temporal_exclusion>100000 ||
       min_keyframe_index<0 || min_keyframe_index>100000 || fast_threshold<1 || fast_threshold>255 ||
       hamming_threshold<1 || hamming_threshold>128 || min_matches<4 || min_matches>100000 ||
       pnp_iterations<1 || pnp_iterations>10000 || solver_iterations<1 || solver_iterations>1000 ||
       skip_distance_m<0. || secondary_score<0. || best_score<=secondary_score || best_score>1. ||
       pnp_reprojection_threshold<=0. || pnp_confidence<=0. || pnp_confidence>=1. ||
       max_yaw_deg<=0. || max_yaw_deg>180. || max_translation_m<=0. ||
       optimization_interval_s<=0. || optimization_interval_s>60. || solver_time_s<0. || graph_huber_delta<=0.)
        throw std::runtime_error("invalid loop option range/dependency");
    if(!vins_topic_prefix.empty() && (vins_topic_prefix.front()!='/' || vins_topic_prefix.back()=='/'))
        throw std::runtime_error("loop_vins_topic_prefix must be empty or an absolute namespace without trailing slash");
}
Options readOptions(const cv::FileStorage &fs) {
    Options o;
    const std::set<std::string> names={"loop_closure_enabled","loop_diagnostics","loop_gpu_brief","loop_gpu_matching",
        "loop_vocabulary_file","loop_brief_pattern_file","loop_vins_topic_prefix","loop_skip_first_keyframes",
        "loop_skip_keyframes","loop_query_results","loop_temporal_exclusion","loop_min_keyframe_index",
        "loop_fast_threshold","loop_hamming_threshold","loop_min_matches","loop_pnp_iterations",
        "loop_solver_iterations","loop_skip_distance_m","loop_best_score","loop_secondary_score",
        "loop_pnp_reprojection_threshold","loop_pnp_confidence","loop_max_yaw_deg","loop_max_translation_m",
        "loop_optimization_interval_s","loop_solver_time_s","loop_graph_huber_delta"};
    std::set<std::string> seen;
    for(auto it=fs.root().begin();it!=fs.root().end();++it) {
        const std::string key=(*it).name();
        if(key.find("loop_")==0 && (!names.count(key) || !seen.insert(key).second))
            throw std::runtime_error("unknown or duplicate loop option: "+key);
    }
    auto number=[&](const char *key,double fallback) {
        auto node=fs[key];if(node.empty())return fallback;
        if(!node.isInt() && !node.isReal())throw std::runtime_error(std::string(key)+" must be numeric");
        double value=static_cast<double>(node);if(!std::isfinite(value))throw std::runtime_error(std::string(key)+" must be finite");
        return value;
    };
    auto integer=[&](const char *key,int fallback) {
        double value=number(key,fallback);
        if(value!=std::floor(value) || value<0. || value>100000.)throw std::runtime_error(std::string(key)+" must be a nonnegative integer");
        return static_cast<int>(value);
    };
    auto flag=[&](const char *key,bool fallback) {
        int value=integer(key,fallback);if(value>1)throw std::runtime_error(std::string(key)+" must be 0/1");return value==1;
    };
    auto text=[&](const char *key,std::string fallback) {
        auto node=fs[key];if(node.empty())return fallback;
        if(!node.isString())throw std::runtime_error(std::string(key)+" must be a string");
        return static_cast<std::string>(node);
    };
    o.enabled=flag("loop_closure_enabled",o.enabled);o.diagnostics=flag("loop_diagnostics",o.diagnostics);
    o.gpu_brief=flag("loop_gpu_brief",o.gpu_brief);o.gpu_matching=flag("loop_gpu_matching",o.gpu_matching);
    o.vocabulary_file=text("loop_vocabulary_file",o.vocabulary_file);
    o.brief_pattern_file=text("loop_brief_pattern_file",o.brief_pattern_file);
    o.vins_topic_prefix=text("loop_vins_topic_prefix",o.vins_topic_prefix);
#define INTEGER(field) o.field=integer("loop_" #field,o.field)
#define NUMBER(field) o.field=number("loop_" #field,o.field)
    INTEGER(skip_first_keyframes);INTEGER(skip_keyframes);INTEGER(query_results);INTEGER(temporal_exclusion);
    INTEGER(min_keyframe_index);INTEGER(fast_threshold);INTEGER(hamming_threshold);INTEGER(min_matches);
    INTEGER(pnp_iterations);INTEGER(solver_iterations);
    NUMBER(skip_distance_m);NUMBER(best_score);NUMBER(secondary_score);NUMBER(pnp_reprojection_threshold);
    NUMBER(pnp_confidence);NUMBER(max_yaw_deg);NUMBER(max_translation_m);NUMBER(optimization_interval_s);
    NUMBER(solver_time_s);NUMBER(graph_huber_delta);
#undef INTEGER
#undef NUMBER
    o.validate();return o;
}
std::string resolveFile(const std::string &configured,const std::string &config_file,const std::string &fallback) {
    std::string path=configured.empty()?fallback:configured;
    if(!path.empty() && path.front()!='/') {
        const auto slash=config_file.find_last_of('/');path=(slash==std::string::npos?".":config_file.substr(0,slash))+"/"+path;
    }
    std::ifstream file(path,std::ios::binary);
    if(!file || file.peek()==std::ifstream::traits_type::eof())throw std::runtime_error("missing/empty loop resource: "+path);
    return path;
}
}
