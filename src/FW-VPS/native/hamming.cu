// Exact uint8 Hamming top-2, including non-word-aligned AKAZE MLDB rows.
// Raw C ABI keeps CUDA independent of Python's CPU-only OpenCV ABI.
#include <cuda_runtime.h>
#include <climits>
#include <cstdio>
#include <stdexcept>
#include <string>

static thread_local std::string error;
static void check(cudaError_t e) { if(e!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(e)); }
struct Context {
    unsigned char *train=nullptr,*query=nullptr;
    int *output=nullptr,rows=0,cols=0,capacity=0;
    ~Context(){cudaFree(train);cudaFree(query);cudaFree(output);}
};
__device__ bool before(int d,int i,int e,int j){return d<e || (d==e && i<j);}
__device__ void insert(int d,int i,int &a,int &ai,int &b,int &bi){
    if(before(d,i,a,ai)){b=a;bi=ai;a=d;ai=i;}
    else if(i!=ai && before(d,i,b,bi)){b=d;bi=i;}
}
__global__ void top2(const unsigned char* q,const unsigned char* t,int n,int cols,int* out){
    const int qi=blockIdx.x,tid=threadIdx.x;
    int a=INT_MAX,b=INT_MAX,ai=INT_MAX,bi=INT_MAX;
    for(int j=tid;j<n;j+=blockDim.x){
        int d=0;
        for(int k=0;k<cols;k++) d+=__popc((unsigned)(q[qi*cols+k]^t[j*cols+k]));
        insert(d,j,a,ai,b,bi);
    }
    __shared__ int ds[128],is[128],ds2[128],is2[128];
    ds[tid]=a;is[tid]=ai;ds2[tid]=b;is2[tid]=bi;__syncthreads();
    for(int s=blockDim.x/2;s>0;s/=2){
        if(tid<s){
            insert(ds[tid+s],is[tid+s],ds[tid],is[tid],ds2[tid],is2[tid]);
            insert(ds2[tid+s],is2[tid+s],ds[tid],is[tid],ds2[tid],is2[tid]);
        }__syncthreads();
    }
    if(!tid){out[qi*4]=is[0];out[qi*4+1]=ds[0];out[qi*4+2]=is2[0];out[qi*4+3]=ds2[0];}
}
extern "C" {
const char* fw_vps_cuda_error(){return error.c_str();}
void* fw_vps_hamming_create(const unsigned char* train,int rows,int cols){
    Context* c=nullptr;
    try{
        if(rows<2||cols<1)throw std::runtime_error("Need at least 2 training descriptors");
        c=new Context;c->rows=rows;c->cols=cols;
        check(cudaMalloc((void**)&c->train,(size_t)rows*cols));
        check(cudaMemcpy(c->train,train,(size_t)rows*cols,cudaMemcpyHostToDevice));return c;
    }catch(const std::exception& e){error=e.what();delete c;return nullptr;}
}
int fw_vps_hamming_knn(void* handle,const unsigned char* query,int rows,int* output){
    try{
        auto* c=(Context*)handle;
        if(rows<1)return 0;
        if(rows>c->capacity){
            cudaFree(c->query);c->query=nullptr;cudaFree(c->output);c->output=nullptr;c->capacity=0;
            check(cudaMalloc((void**)&c->query,(size_t)rows*c->cols));
            check(cudaMalloc((void**)&c->output,(size_t)rows*4*sizeof(int)));c->capacity=rows;
        }
        check(cudaMemcpy(c->query,query,(size_t)rows*c->cols,cudaMemcpyHostToDevice));
        top2<<<rows,128>>>(c->query,c->train,c->rows,c->cols,c->output);
        check(cudaGetLastError());
        check(cudaMemcpy(output,c->output,(size_t)rows*4*sizeof(int),cudaMemcpyDeviceToHost));return 0;
    }catch(const std::exception& e){error=e.what();return -1;}
}
void fw_vps_hamming_destroy(void* handle){delete (Context*)handle;}
}
