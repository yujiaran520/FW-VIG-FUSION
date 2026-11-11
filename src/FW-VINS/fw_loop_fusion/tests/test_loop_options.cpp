#include "../src/loop_options.h"
#include <iostream>
#include <stdexcept>
#include <vector>

static void require(bool condition) {if(!condition)throw std::runtime_error("loop option assertion failed");}
static loop_closure::Options parse(const std::string &text) {
    cv::FileStorage fs("%YAML:1.0\n---\n"+text,cv::FileStorage::READ|cv::FileStorage::MEMORY);
    return loop_closure::readOptions(fs);
}
static void requireSameOptions(const loop_closure::Options &actual,const loop_closure::Options &expected) {
#define SAME(field) if(actual.field!=expected.field)throw std::runtime_error("loop configuration changed " #field)
    SAME(enabled);SAME(diagnostics);SAME(gpu_brief);SAME(gpu_matching);
    SAME(vocabulary_file);SAME(brief_pattern_file);SAME(vins_topic_prefix);
    SAME(skip_first_keyframes);SAME(skip_keyframes);SAME(query_results);SAME(temporal_exclusion);
    SAME(min_keyframe_index);SAME(fast_threshold);SAME(hamming_threshold);SAME(min_matches);
    SAME(pnp_iterations);SAME(solver_iterations);SAME(skip_distance_m);SAME(best_score);SAME(secondary_score);
    SAME(pnp_reprojection_threshold);SAME(pnp_confidence);SAME(max_yaw_deg);SAME(max_translation_m);
    SAME(optimization_interval_s);SAME(solver_time_s);SAME(graph_huber_delta);
#undef SAME
}

// Independent pre-simplification values from the six main configurations.
static const std::string legacyMainConfiguration=R"(loop_closure_enabled: 0
loop_vocabulary_file: "../../support_files/brief_k10L6.bin"
loop_brief_pattern_file: "../../support_files/brief_pattern.yml"
loop_vins_topic_prefix: ""
loop_diagnostics: 1
loop_gpu_brief: 0
loop_gpu_matching: 0
loop_skip_first_keyframes: 10
loop_skip_keyframes: 0
loop_skip_distance_m: 0.0
loop_query_results: 4
loop_temporal_exclusion: 50
loop_min_keyframe_index: 50
loop_best_score: 0.05
loop_secondary_score: 0.015
loop_fast_threshold: 20
loop_hamming_threshold: 80
loop_min_matches: 25
loop_pnp_iterations: 100
loop_pnp_reprojection_threshold: 0.021739130434782608
loop_pnp_confidence: 0.99
loop_max_yaw_deg: 30.0
loop_max_translation_m: 20.0
loop_optimization_interval_s: 2.0
loop_solver_iterations: 5
loop_solver_time_s: 0.0
loop_graph_huber_delta: 0.1
)";
static const std::string minimalConfiguration=R"(loop_closure_enabled: 0
loop_vocabulary_file: "../../support_files/brief_k10L6.bin"
loop_brief_pattern_file: "../../support_files/brief_pattern.yml"
loop_vins_topic_prefix: ""
loop_diagnostics: 1
loop_gpu_brief: 0
loop_gpu_matching: 0
loop_solver_time_s: 0.0
)";

int main(int argc,char **argv) {
    try {
        auto o=parse("imu: 1\n");
        require(o.enabled && !o.gpu_brief && !o.gpu_matching && o.min_matches==25 && o.best_score==.05);
        auto custom=parse("loop_closure_enabled: 0\nloop_gpu_matching: 1\nloop_vins_topic_prefix: \"\"\nloop_pnp_iterations: 200\n");
        require(!custom.enabled && custom.gpu_matching && custom.vins_topic_prefix.empty() && custom.pnp_iterations==200);
        const auto previous=parse(legacyMainConfiguration);
        requireSameOptions(parse(minimalConfiguration),previous);
        auto defaultsForMain=loop_closure::Options();defaultsForMain.enabled=false;defaultsForMain.diagnostics=true;
        defaultsForMain.vins_topic_prefix="";defaultsForMain.vocabulary_file="../../support_files/brief_k10L6.bin";
        defaultsForMain.brief_pattern_file="../../support_files/brief_pattern.yml";
        requireSameOptions(previous,defaultsForMain);
        for(int enabled:{0,1})for(int brief:{0,1})for(int matching:{0,1}) {
            const auto selected=parse("loop_closure_enabled: "+std::to_string(enabled)+"\nloop_gpu_brief: "+
                std::to_string(brief)+"\nloop_gpu_matching: "+std::to_string(matching)+"\n");
            auto expected=loop_closure::Options();expected.enabled=enabled;expected.gpu_brief=brief;expected.gpu_matching=matching;
            requireSameOptions(selected,expected);
        }
        const auto advanced=parse(minimalConfiguration+"loop_pnp_iterations: 200\nloop_min_matches: 40\n");
        auto expected=previous;expected.pnp_iterations=200;expected.min_matches=40;
        requireSameOptions(advanced,expected);
        auto limited=previous;limited.solver_time_s=.02;
        auto limitedText=minimalConfiguration;const std::string budget="loop_solver_time_s: 0.0";
        limitedText.replace(limitedText.find(budget),budget.size(),"loop_solver_time_s: 0.02");
        requireSameOptions(parse(limitedText),limited);
        requireSameOptions(parse(minimalConfiguration),previous);
        requireSameOptions(parse("imu: 1\n"),loop_closure::Options());
        const std::vector<std::string> invalid={"loop_gpu_matching: 2\n","loop_min_matches: 3\n",
            "loop_pnp_confidence: 1.0\n","loop_best_score: 0.01\n","loop_solver_time_s: -1\n",
            "loop_skip_keyframes: 1.2\n","loop_fast_threshold: \"20\"\n","loop_gpu_matchng: 1\n",
            "loop_closure_enabled: 1\nloop_closure_enabled: 0\n","loop_vins_topic_prefix: \"relative\"\n",
            "loop_query_results: 1\n","loop_temporal_exclusion: .Nan\n"};
        for(const auto &text:invalid) {
            bool rejected=false;try {parse(text);}catch(const std::exception&){rejected=true;}require(rejected);
        }
        require(argc==2);
        for(const auto &name:{"d435i_imu_mono.yaml","d435i_imu_stereo.yaml","cuav_imu_forward_mono.yaml",
                             "cuav_imu_forward_stereo.yaml","cuav_imu_45deg_mono.yaml","cuav_imu_45deg_stereo.yaml"}) {
            const std::string path=std::string(argv[1])+"/"+name;
            cv::FileStorage fs(path,cv::FileStorage::READ);require(fs.isOpened());
            auto config=loop_closure::readOptions(fs);
            requireSameOptions(config,previous);
            require(!config.enabled && !config.gpu_brief && !config.gpu_matching && config.vins_topic_prefix.empty());
            // Source distributions do not include the optional vocabulary binary.
            // The resolver must still reject missing resources; disabled configs
            // may be tested without pretending that a real vocabulary was loaded.
            try {require(!loop_closure::resolveFile(config.vocabulary_file,path,"").empty());}
            catch(const std::runtime_error &error) {
                require(!config.enabled);
                require(std::string(error.what()).find("missing/empty loop resource:")==0);
            }
            require(!loop_closure::resolveFile(config.brief_pattern_file,path,"").empty());
        }
        bool missing=false;try{loop_closure::resolveFile("missing", "/config/a.yaml", "");}
        catch(const std::exception&){missing=true;}require(missing);
        std::cout<<"PASS: all 27 fields equivalent, defaults, overrides/reset, 12 rejections, six configurations; missing optional vocabulary rejected\n";
        return 0;
    } catch(const std::exception &error) {std::cerr<<error.what()<<'\n';return 1;}
}
