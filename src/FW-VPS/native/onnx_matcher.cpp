// Small synchronous C ABI for the copied SuperVINS ONNX contracts.
// No ROS, OpenCV, Python ONNX Runtime, or borrowed output-buffer lifetime.
#include <onnxruntime_cxx_api.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
thread_local std::string error;
void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}
struct Runner {
    Ort::Env env{ORT_LOGGING_LEVEL_WARNING, "fw_vps_onnx_cuda"};
    Ort::SessionOptions options;
    std::unique_ptr<Ort::Session> extractor, matcher;
    int minimum;
    Runner(const char* sp, const char* lg, int memory_mb, int min_points)
        : minimum(min_points) {
        require(memory_mb > 0 && min_points >= 0 && min_points <= 4096, "Invalid CUDA limits");
        options.SetIntraOpNumThreads(1);
        options.SetInterOpNumThreads(1);
        options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        OrtCUDAProviderOptions cuda{};
        cuda.device_id = 0;
        cuda.gpu_mem_limit = static_cast<size_t>(memory_mb) * 1024 * 1024;
        cuda.arena_extend_strategy = 1;
        cuda.cudnn_conv_algo_search = OrtCudnnConvAlgoSearchHeuristic;
        cuda.do_copy_in_default_stream = 1;
        options.AppendExecutionProvider_CUDA(cuda); // Failure is fatal; never retry CPU-only.
        extractor = std::make_unique<Ort::Session>(env, sp, options);
        matcher = std::make_unique<Ort::Session>(env, lg, options);
        validate(*extractor, {"image"}, {"keypoints", "scores", "descriptors"},
                 {ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT},
                 {ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
                  ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT});
        validate(*matcher, {"kpts0", "kpts1", "desc0", "desc1"}, {"matches0", "mscores0"},
                 std::vector<ONNXTensorElementDataType>(4, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT),
                 {ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT});
    }
    static void validate(Ort::Session& session, std::vector<const char*> inputs,
                         std::vector<const char*> outputs,
                         std::vector<ONNXTensorElementDataType> itypes,
                         std::vector<ONNXTensorElementDataType> otypes) {
        require(session.GetInputCount() == inputs.size() && session.GetOutputCount() == outputs.size(),
                "Unexpected model input/output count");
        Ort::AllocatorWithDefaultOptions allocator;
        for (size_t i = 0; i < inputs.size(); ++i) {
            require(std::string(session.GetInputNameAllocated(i, allocator).get()) == inputs[i],
                    "Unexpected model input name");
            require(session.GetInputTypeInfo(i).GetTensorTypeAndShapeInfo().GetElementType() == itypes[i],
                    "Unexpected model input type");
        }
        for (size_t i = 0; i < outputs.size(); ++i) {
            require(std::string(session.GetOutputNameAllocated(i, allocator).get()) == outputs[i],
                    "Unexpected model output name");
            require(session.GetOutputTypeInfo(i).GetTensorTypeAndShapeInfo().GetElementType() == otypes[i],
                    "Unexpected model output type");
        }
    }
};
Ort::Value tensor(float* data, size_t count, const std::vector<int64_t>& shape) {
    auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    return Ort::Value::CreateTensor<float>(memory, data, count, shape.data(), shape.size());
}
}

extern "C" {
const char* fw_vps_onnx_error() { return error.c_str(); }
void* fw_vps_onnx_create(const char* sp, const char* lg, int memory_mb, int minimum) {
    try {
        error.clear();
        return new Runner(sp, lg, memory_mb, minimum);
    } catch (const std::exception& e) { error = e.what(); return nullptr; }
}
void fw_vps_onnx_destroy(void* handle) { delete static_cast<Runner*>(handle); }

// Return feature count, or -1. Arrays are caller-owned, capacity is explicit.
int fw_vps_onnx_extract(void* handle, float* image, int height, int width, int capacity,
                      float* points, float* scores, float* descriptors) {
    try {
        error.clear();
        require(handle && image && points && scores && descriptors && height >= 8 && width >= 8 &&
                capacity >= 1, "Invalid extractor arrays");
        auto& r = *static_cast<Runner*>(handle);
        auto input = tensor(image, static_cast<size_t>(height)*width, {1, 1, height, width});
        const char* ins[] = {"image"};
        const char* outs[] = {"keypoints", "scores", "descriptors"};
        auto result = r.extractor->Run(Ort::RunOptions{nullptr}, ins, &input, 1, outs, 3);
        auto shape = result[0].GetTensorTypeAndShapeInfo().GetShape();
        require(shape.size() == 3 && shape[0] == 1 && shape[2] == 2 && shape[1] >= 0,
                "Invalid keypoint output shape");
        const size_t n = static_cast<size_t>(shape[1]);
        require(result[1].GetTensorTypeAndShapeInfo().GetShape() == std::vector<int64_t>({1, shape[1]}) &&
                result[2].GetTensorTypeAndShapeInfo().GetShape() == std::vector<int64_t>({1, shape[1], 256}),
                "Invalid score/descriptor output shape");
        auto xy = result[0].GetTensorData<int64_t>();
        auto sc = result[1].GetTensorData<float>();
        auto desc = result[2].GetTensorData<float>();
        std::vector<size_t> order(n);
        std::iota(order.begin(), order.end(), 0);
        for (size_t i = 0; i < n; ++i) require(std::isfinite(sc[i]), "Nonfinite feature score");
        std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return sc[a] > sc[b]; });
        const size_t keep = std::min(n, static_cast<size_t>(capacity));
        for (size_t j = 0; j < keep; ++j) {
            size_t i = order[j];
            require(xy[2*i] >= 0 && xy[2*i] < width && xy[2*i+1] >= 0 && xy[2*i+1] < height,
                    "Keypoint outside image");
            points[2*j] = static_cast<float>(xy[2*i]);
            points[2*j+1] = static_cast<float>(xy[2*i+1]);
            scores[j] = sc[i];
            std::memcpy(descriptors+256*j, desc+256*i, 256*sizeof(float));
        }
        return static_cast<int>(keep);
    } catch (const std::exception& e) { error = e.what(); return -1; }
}

// Inputs already normalized with (xy - [w,h]/2)/(max(w,h)/2).
// Output uses real feature indices only; padding can NEVER count as evidence.
int fw_vps_onnx_match(void* handle, float* points0, float* desc0, int n0,
                    float* points1, float* desc1, int n1, int capacity,
                    int64_t* pairs, float* scores) {
    try {
        error.clear();
        require(handle && n0 >= 0 && n1 >= 0 && capacity >= 0, "Invalid matching counts");
        if (!n0 || !n1) return 0;
        require(points0 && points1 && desc0 && desc1 && pairs && scores, "Invalid matching arrays");
        auto& r = *static_cast<Runner*>(handle);
        const int a = std::max(n0, r.minimum), b = std::max(n1, r.minimum);
        std::vector<float> p0(2*a, -10.f), p1(2*b, -10.f), d0(256*a, 0.f), d1(256*b, 0.f);
        std::copy_n(points0, 2*n0, p0.data()); std::copy_n(points1, 2*n1, p1.data());
        std::copy_n(desc0, 256*n0, d0.data()); std::copy_n(desc1, 256*n1, d1.data());
        std::vector<Ort::Value> inputs;
        inputs.push_back(tensor(p0.data(), p0.size(), {1,a,2}));
        inputs.push_back(tensor(p1.data(), p1.size(), {1,b,2}));
        inputs.push_back(tensor(d0.data(), d0.size(), {1,a,256}));
        inputs.push_back(tensor(d1.data(), d1.size(), {1,b,256}));
        const char* ins[] = {"kpts0", "kpts1", "desc0", "desc1"};
        const char* outs[] = {"matches0", "mscores0"};
        auto result = r.matcher->Run(Ort::RunOptions{nullptr}, ins, inputs.data(), 4, outs, 2);
        auto shape = result[0].GetTensorTypeAndShapeInfo().GetShape();
        require(shape.size() == 2 && shape[1] == 2 && shape[0] >= 0 &&
                result[1].GetTensorTypeAndShapeInfo().GetShape() == std::vector<int64_t>({shape[0]}),
                "Invalid matcher output shape");
        auto indices = result[0].GetTensorData<int64_t>();
        auto confidence = result[1].GetTensorData<float>();
        int count = 0;
        for (int64_t i = 0; i < shape[0]; ++i) {
            int64_t x = indices[2*i], y = indices[2*i+1];
            require(x >= 0 && y >= 0 && x < a && y < b && std::isfinite(confidence[i]),
                    "Invalid match index/score");
            if (x >= n0 || y >= n1) continue;
            require(count < capacity, "Matcher output exceeds capacity");
            pairs[2*count] = x; pairs[2*count+1] = y; scores[count++] = confidence[i];
        }
        return count;
    } catch (const std::exception& e) { error = e.what(); return -1; }
}

}
