#pragma once
#include <opencv2/core.hpp>
#include <opencv2/features2d.hpp>
#include <boost/dynamic_bitset.hpp>
#include <vector>

namespace loop_closure {
using Descriptor=boost::dynamic_bitset<>;
bool cudaCompiled();
void checkCuda(); // Throws on unavailable CUDA; never silently falls back.
void briefGpu(const cv::Mat &image,const std::vector<cv::KeyPoint> &points,
              const std::vector<int> &x1,const std::vector<int> &y1,
              const std::vector<int> &x2,const std::vector<int> &y2,std::vector<Descriptor> &descriptors);
void matchGpu(const std::vector<Descriptor> &queries,const std::vector<Descriptor> &train,
              std::vector<int> &indices,std::vector<int> &distances);
}
