#include "../src/loop_gpu.h"
#include "../src/ThirdParty/DVision/BRIEF.h"
#include <opencv2/imgcodecs.hpp>
#include <algorithm>
#include <chrono>
#include <iostream>
#include <stdexcept>

using Clock=std::chrono::steady_clock;
template<class Function> double medianTime(Function function) {
    for(int i=0;i<3;++i)function();
    std::vector<double> times;
    for(int i=0;i<21;++i) {auto start=Clock::now();function();
        times.push_back(std::chrono::duration<double,std::milli>(Clock::now()-start).count());}
    std::sort(times.begin(),times.end());return times[times.size()/2];
}
static void cpuMatch(const std::vector<loop_closure::Descriptor> &queries,
                     const std::vector<loop_closure::Descriptor> &train,std::vector<int> &indices,std::vector<int> &distances) {
    indices.assign(queries.size(),-1);distances.assign(queries.size(),257);
    for(size_t i=0;i<queries.size();++i)for(size_t j=0;j<train.size();++j) {
        int distance=(queries[i]^train[j]).count();
        if(distance<distances[i]){distances[i]=distance;indices[i]=j;}
    }
}
int main(int argc,char **argv) {
    if(argc<2)return 1;
    if(!loop_closure::cudaCompiled()) {
        bool rejected=false;try{loop_closure::checkCuda();}catch(const std::exception&){rejected=true;}
        if(!rejected)return 1;
        std::cout<<"PASS: CPU-only build explicitly rejects GPU; SKIP numerical CUDA equivalence\n";return 77;
    }
    try {
        loop_closure::checkCuda();
        cv::FileStorage fs(argv[1],cv::FileStorage::READ);
        std::vector<int> x1,y1,x2,y2;fs["x1"]>>x1;fs["y1"]>>y1;fs["x2"]>>x2;fs["y2"]>>y2;
        DVision::BRIEF brief;brief.importPairs(x1,y1,x2,y2);
        cv::RNG rng(20261013);cv::Mat image(480,640,CV_8UC1);rng.fill(image,cv::RNG::UNIFORM,0,256);
        std::cout<<"points,queries,train,cpu_brief_ms,gpu_brief_ms,cpu_match_ms,gpu_match_ms\n";
        for(int count:{150,500,2000,5000}) {
            std::vector<cv::KeyPoint> points;
            for(int i=0;i<count;++i)points.emplace_back(cv::Point2f(rng.uniform(-2.f,642.f),rng.uniform(-2.f,482.f)),1.f);
            std::vector<loop_closure::Descriptor> cpu,gpu;
            auto cpuBrief=[&]{brief.compute(image,points,cpu);};
            auto gpuBrief=[&]{loop_closure::briefGpu(image,points,x1,y1,x2,y2,gpu);};
            cpuBrief();gpuBrief();if(cpu!=gpu)throw std::runtime_error("CPU/GPU BRIEF differs");
            std::vector<loop_closure::Descriptor> queries(cpu.begin(),cpu.begin()+std::min(count,150));
            for(size_t i=0;i<queries.size();++i) {
                if(i%2)for(int bit=0;bit<256;++bit)queries[i][bit]=rng.uniform(0,2)!=0;
                else queries[i].flip(i%256);
            }
            // Include exact ties and non-byte-aligned bit ordering in matching tests.
            cpu.push_back(cpu.front());cpu.push_back(loop_closure::Descriptor(256));
            std::vector<int> ci,cd,gi,gd;
            auto cm=[&]{cpuMatch(queries,cpu,ci,cd);};auto gm=[&]{loop_closure::matchGpu(queries,cpu,gi,gd);};
            cm();gm();if(ci!=gi || cd!=gd)throw std::runtime_error("CPU/GPU Hamming/tie-break differs");
            double cb=medianTime(cpuBrief),gb=medianTime(gpuBrief);
            // Restore the tie descriptors overwritten by cpuBrief above.
            cpu.push_back(cpu.front());cpu.push_back(loop_closure::Descriptor(256));
            std::cout<<count<<','<<queries.size()<<','<<cpu.size()<<','<<cb<<','<<gb<<','<<medianTime(cm)<<','<<medianTime(gm)<<'\n';
        }
        std::vector<loop_closure::Descriptor> empty,out;std::vector<cv::KeyPoint> no_points;
        loop_closure::briefGpu(image,no_points,x1,y1,x2,y2,out);
        if(!out.empty())throw std::runtime_error("empty BRIEF failed");
        std::vector<int> indices,distances;loop_closure::matchGpu(empty,empty,indices,distances);
        if(!indices.empty() || !distances.empty())throw std::runtime_error("empty match failed");
        std::cout<<"PASS: exact BRIEF bits and Hamming indices/distances\n";
        if(argc>2)std::cout<<"image,fast_points,window_points,cpu_extract_ms,gpu_extract_ms,cpu_match_ms,gpu_match_ms\n";
        for(int arg=2;arg<argc;++arg) {
            cv::Mat real=cv::imread(argv[arg],cv::IMREAD_GRAYSCALE);
            if(real.empty())throw std::runtime_error("cannot read benchmark image");
            std::vector<cv::KeyPoint> fast,window;
            cv::FAST(real,fast,20,true);
            for(size_t i=0;i<std::min(size_t(150),fast.size());++i)window.push_back(fast[i*fast.size()/std::min(size_t(150),fast.size())]);
            std::vector<loop_closure::Descriptor> all_cpu,all_gpu,win_cpu,win_gpu;
            auto cpuExtract=[&]{cv::FAST(real,fast,20,true);brief.compute(real,fast,all_cpu);brief.compute(real,window,win_cpu);};
            auto gpuExtract=[&]{cv::FAST(real,fast,20,true);loop_closure::briefGpu(real,fast,x1,y1,x2,y2,all_gpu);
                loop_closure::briefGpu(real,window,x1,y1,x2,y2,win_gpu);};
            cpuExtract();gpuExtract();if(all_cpu!=all_gpu || win_cpu!=win_gpu)throw std::runtime_error("real-image BRIEF differs");
            std::vector<int> ci,cd,gi,gd;
            auto cm=[&]{cpuMatch(win_cpu,all_cpu,ci,cd);};auto gm=[&]{loop_closure::matchGpu(win_cpu,all_cpu,gi,gd);};
            cm();gm();if(ci!=gi || cd!=gd)throw std::runtime_error("real-image matching differs");
            std::cout<<argv[arg]<<','<<fast.size()<<','<<window.size()<<','<<medianTime(cpuExtract)<<','<<medianTime(gpuExtract)
                <<','<<medianTime(cm)<<','<<medianTime(gm)<<'\n';
        }
        return 0;
    } catch(const std::exception &error){std::cerr<<error.what()<<'\n';return 1;}
}
