#include "../src/loop_options.h"
#include <iostream>
#include <stdexcept>
#include <vector>

static void require(bool condition) {if(!condition)throw std::runtime_error("loop option assertion failed");}
static loop_closure::Options parse(const std::string &text) {
    cv::FileStorage fs("%YAML:1.0\n---\n"+text,cv::FileStorage::READ|cv::FileStorage::MEMORY);
    return loop_closure::readOptions(fs);
}
int main(int argc,char **argv) {
    try {
        auto o=parse("imu: 1\n");
        require(o.enabled && !o.gpu_brief && !o.gpu_matching && o.min_matches==25 && o.best_score==.05);
        auto custom=parse("loop_closure_enabled: 0\nloop_gpu_matching: 1\nloop_vins_topic_prefix: \"\"\nloop_pnp_iterations: 200\n");
        require(!custom.enabled && custom.gpu_matching && custom.vins_topic_prefix.empty() && custom.pnp_iterations==200);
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
            require(!config.enabled && !config.gpu_brief && !config.gpu_matching && config.vins_topic_prefix.empty());
            require(!loop_closure::resolveFile(config.vocabulary_file,path,"").empty());
            require(!loop_closure::resolveFile(config.brief_pattern_file,path,"").empty());
        }
        bool missing=false;try{loop_closure::resolveFile("missing", "/config/a.yaml", "");}
        catch(const std::exception&){missing=true;}require(missing);
        std::cout<<"PASS: defaults, overrides, 12 rejections, six configurations/resources\n";
        return 0;
    } catch(const std::exception &error) {std::cerr<<error.what()<<'\n';return 1;}
}
