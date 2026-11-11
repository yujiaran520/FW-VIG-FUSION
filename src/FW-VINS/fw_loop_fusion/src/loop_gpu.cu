#include "loop_gpu.h"
#include <opencv2/imgproc.hpp>
#include <cuda_runtime.h>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace loop_closure {
namespace {
void checked(cudaError_t error) {
    if(error!=cudaSuccess)throw std::runtime_error(std::string("loop CUDA: ")+cudaGetErrorString(error));
}
template<class T> struct Buffer {
    T *data=nullptr;
    explicit Buffer(size_t count){if(count)checked(cudaMalloc(reinterpret_cast<void**>(&data),count*sizeof(T)));}
    ~Buffer(){if(data)cudaFree(data);}
    Buffer(const Buffer&)=delete;Buffer&operator=(const Buffer&)=delete;
};
__global__ void briefKernel(const unsigned char *image,int width,int height,const float2 *points,
                            const int4 *pattern,unsigned char *output,int count) {
    int index=blockIdx.x*blockDim.x+threadIdx.x;
    if(index>=count*32)return;
    int point=index/32,byte=index%32;unsigned char value=0;
    for(int bit=0;bit<8;++bit) {
        int4 pair=pattern[byte*8+bit];float2 p=points[point];
        int xa=int(p.x+pair.x),ya=int(p.y+pair.y),xb=int(p.x+pair.z),yb=int(p.y+pair.w);
        if(xa>=0 && xa<width && xb>=0 && xb<width && ya>=0 && ya<height && yb>=0 && yb<height &&
           image[ya*width+xa]<image[yb*width+xb])value|=1u<<bit;
    }
    output[index]=value;
}
__global__ void matchKernel(const unsigned long long *queries,const unsigned long long *train,int count,
                            int *indices,int *distances) {
    int query=blockIdx.x,thread=threadIdx.x;
    int best=257,best_index=-1;
    for(int candidate=thread;candidate<count;candidate+=blockDim.x) {
        int distance=0;
        for(int word=0;word<4;++word)distance+=__popcll(queries[4*query+word]^train[4*candidate+word]);
        if(distance<best || (distance==best && candidate<best_index)){best=distance;best_index=candidate;}
    }
    __shared__ int scores[128],ids[128];scores[thread]=best;ids[thread]=best_index;__syncthreads();
    for(int step=64;step>0;step/=2) {
        if(thread<step && (scores[thread+step]<scores[thread] ||
            (scores[thread+step]==scores[thread] && ids[thread+step]>=0 && (ids[thread]<0 || ids[thread+step]<ids[thread])))) {
            scores[thread]=scores[thread+step];ids[thread]=ids[thread+step];
        }
        __syncthreads();
    }
    if(thread==0){indices[query]=ids[0];distances[query]=scores[0];}
}
std::vector<unsigned long long> packed(const std::vector<Descriptor> &descriptors) {
    std::vector<unsigned long long> words(descriptors.size()*4,0);
    for(size_t row=0;row<descriptors.size();++row) {
        if(descriptors[row].size()!=256)throw std::runtime_error("loop GPU requires 256-bit vocabulary-compatible BRIEF");
        for(int bit=0;bit<256;++bit)if(descriptors[row][bit])words[row*4+bit/64]|=1ULL<<(bit%64);
    }
    return words;
}
}
bool cudaCompiled(){return true;}
void checkCuda(){int count=0;checked(cudaGetDeviceCount(&count));if(count<1)throw std::runtime_error("loop CUDA: no CUDA device");}

void briefGpu(const cv::Mat &image,const std::vector<cv::KeyPoint> &points,
              const std::vector<int> &x1,const std::vector<int> &y1,const std::vector<int> &x2,
              const std::vector<int> &y2,std::vector<Descriptor> &descriptors) {
    if(image.type()!=CV_8UC1 || x1.size()!=256 || y1.size()!=256 || x2.size()!=256 || y2.size()!=256)
        throw std::runtime_error("loop GPU BRIEF requires mono8 image and matching 256-test pattern");
    descriptors.clear();if(points.empty())return;
    // CPU GaussianBlur intentionally matches DVision exactly. CUDA blur rounding
    // must not change descriptor bits against a fixed pretrained vocabulary.
    cv::Mat blurred;cv::GaussianBlur(image,blurred,cv::Size(9,9),2.,2.);
    if(!blurred.isContinuous())blurred=blurred.clone();
    std::vector<float2> coordinates;coordinates.reserve(points.size());
    for(const auto &point:points)coordinates.push_back(make_float2(point.pt.x,point.pt.y));
    std::vector<int4> pairs(256);
    for(int bit=0;bit<256;++bit)pairs[bit]=make_int4(x1[bit],y1[bit],x2[bit],y2[bit]);
    Buffer<unsigned char> gpu_image(blurred.total()),gpu_output(points.size()*32);
    Buffer<float2> gpu_points(points.size());Buffer<int4> gpu_pattern(256);
    checked(cudaMemcpy(gpu_image.data,blurred.data,blurred.total(),cudaMemcpyHostToDevice));
    checked(cudaMemcpy(gpu_points.data,coordinates.data(),coordinates.size()*sizeof(float2),cudaMemcpyHostToDevice));
    checked(cudaMemcpy(gpu_pattern.data,pairs.data(),pairs.size()*sizeof(int4),cudaMemcpyHostToDevice));
    briefKernel<<<(points.size()*32+127)/128,128>>>(gpu_image.data,blurred.cols,blurred.rows,gpu_points.data,gpu_pattern.data,gpu_output.data,points.size());
    checked(cudaGetLastError());std::vector<unsigned char> bytes(points.size()*32);
    checked(cudaMemcpy(bytes.data(),gpu_output.data,bytes.size(),cudaMemcpyDeviceToHost));
    descriptors.assign(points.size(),Descriptor(256));
    for(size_t row=0;row<points.size();++row)for(int bit=0;bit<256;++bit)
        if(bytes[row*32+bit/8]&(1u<<(bit%8)))descriptors[row].set(bit);
}

void matchGpu(const std::vector<Descriptor> &queries,const std::vector<Descriptor> &train,
              std::vector<int> &indices,std::vector<int> &distances) {
    indices.assign(queries.size(),-1);distances.assign(queries.size(),257);
    if(queries.empty() || train.empty())return;
    auto q=packed(queries),t=packed(train);
    Buffer<unsigned long long> gpu_queries(q.size()),gpu_train(t.size());Buffer<int> gpu_indices(queries.size()),gpu_distances(queries.size());
    checked(cudaMemcpy(gpu_queries.data,q.data(),q.size()*sizeof(q[0]),cudaMemcpyHostToDevice));
    checked(cudaMemcpy(gpu_train.data,t.data(),t.size()*sizeof(t[0]),cudaMemcpyHostToDevice));
    matchKernel<<<queries.size(),128>>>(gpu_queries.data,gpu_train.data,train.size(),gpu_indices.data,gpu_distances.data);
    checked(cudaGetLastError());checked(cudaMemcpy(indices.data(),gpu_indices.data,indices.size()*sizeof(int),cudaMemcpyDeviceToHost));
    checked(cudaMemcpy(distances.data(),gpu_distances.data,distances.size()*sizeof(int),cudaMemcpyDeviceToHost));
}
}
