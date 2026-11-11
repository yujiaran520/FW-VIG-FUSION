// Separate profiling preflight; production bridge and its timing are untouched.
#include <onnxruntime_cxx_api.h>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    try {
        if (argc != 4) throw std::runtime_error("Usage: probe model sp|lg profile_prefix");
        Ort::Env env(ORT_LOGGING_LEVEL_WARNING,"fw_vps_fp16_probe");
        Ort::SessionOptions options;
        options.SetIntraOpNumThreads(1);options.SetInterOpNumThreads(1);
        options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        options.EnableProfiling(argv[3]);
        OrtCUDAProviderOptions cuda{};
        cuda.device_id=0;cuda.gpu_mem_limit=512UL*1024*1024;cuda.arena_extend_strategy=1;
        cuda.cudnn_conv_algo_search=OrtCudnnConvAlgoSearchHeuristic;cuda.do_copy_in_default_stream=1;
        options.AppendExecutionProvider_CUDA(cuda);
        Ort::Session session(env,argv[1],options);
        bool sp=std::string(argv[2])=="sp";
        if (!sp && std::string(argv[2])!="lg") throw std::runtime_error("Invalid kind");
        auto memory=Ort::MemoryInfo::CreateCpu(OrtArenaAllocator,OrtMemTypeDefault);
        std::vector<std::vector<float>> storage;
        std::vector<std::vector<int64_t>> shapes;
        std::vector<const char*> input_names,output_names;
        if (sp) {
            shapes={{1,1,512,612}};storage.emplace_back(512*612,.5f);
            input_names={"image"};output_names={"keypoints","scores","descriptors"};
        } else {
            shapes={{1,512,2},{1,512,2},{1,512,256},{1,512,256}};
            for (auto& shape:shapes) {
                size_t n=1;for (auto d:shape)n*=d;
                storage.emplace_back(n);
                for(size_t j=0;j<n;++j) storage.back()[j]=std::sin(float(j)*.017f)*.0625f;
            }
            input_names={"kpts0","kpts1","desc0","desc1"};output_names={"matches0","mscores0"};
        }
        std::vector<Ort::Value> inputs;
        for(size_t j=0;j<storage.size();++j) {
            if(session.GetInputTypeInfo(j).GetTensorTypeAndShapeInfo().GetElementType()!=ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT)
                throw std::runtime_error("Expected original FLOAT external ABI");
            inputs.push_back(Ort::Value::CreateTensor<float>(memory,storage[j].data(),storage[j].size(),shapes[j].data(),shapes[j].size()));
        }
        for(int iteration=0;iteration<2;++iteration) {
            auto output=session.Run(Ort::RunOptions{nullptr},input_names.data(),inputs.data(),inputs.size(),output_names.data(),output_names.size());
            for(auto& value:output) {
                auto info=value.GetTensorTypeAndShapeInfo();
                if(info.GetElementType()==ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
                    auto data=value.GetTensorData<float>();
                    for(size_t i=0;i<info.GetElementCount();++i)
                        if(!std::isfinite(data[i]))throw std::runtime_error("Nonfinite probe output");
                }
            }
        }
        Ort::AllocatorWithDefaultOptions allocator;
        auto profile=session.EndProfilingAllocated(allocator);
        std::cout<<"PROFILE "<<profile.get()<<"\n";
        return 0;
    } catch(const std::exception& e) {std::cerr<<e.what()<<"\n";return 1;}
}
