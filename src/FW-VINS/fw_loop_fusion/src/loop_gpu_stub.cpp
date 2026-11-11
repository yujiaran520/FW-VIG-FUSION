#include "loop_gpu.h"
#include <stdexcept>
namespace loop_closure {
bool cudaCompiled(){return false;}
void checkCuda(){throw std::runtime_error("loop GPU requested but fw_loop_fusion was built without CUDA");}
void briefGpu(const cv::Mat&,const std::vector<cv::KeyPoint>&,const std::vector<int>&,const std::vector<int>&,
              const std::vector<int>&,const std::vector<int>&,std::vector<Descriptor>&){checkCuda();}
void matchGpu(const std::vector<Descriptor>&,const std::vector<Descriptor>&,std::vector<int>&,std::vector<int>&){checkCuda();}
}
