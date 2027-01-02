// Fused FP64 sample terms. ATen handles reductions and the small dense solves.
namespace {
__device__ double sigmoid64(double x) { return 1./(1.+exp(-x)); }
__device__ double softplus64(double x) { return fmax(x,0.)+log1p(exp(-fabs(x))); }

__global__ void firth_terms(const double* eta, const double* y, double* out,
                            int64_t n, int64_t size) {
    int64_t i=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if (i>=size) return;
    double e=eta[i], p=sigmoid64(e);
    out[i]=p;
    out[size+i]=p*sigmoid64(-e);
    out[2*size+i]=-softplus64((1.-2.*y[i%n])*e);
}

__global__ void spa_terms(const double* a,const double* eta,const double* p,
                          const double* t,double* out,int64_t n,int64_t size) {
    int64_t i=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if (i>=size) return;
    double x=a[i], e=eta[i%n]+x*t[i/n], q=sigmoid64(e);
    out[i]=(q-p[i%n])*x;
    out[size+i]=q*sigmoid64(-e)*x*x;
}
}
void firth_cuda(const double* e,const double* y,double* out,int64_t n,int64_t size,cudaStream_t s) {
    firth_terms<<<(size+255)/256,256,0,s>>>(e,y,out,n,size);
}
void spa_cuda(const double* a,const double* e,const double* p,const double* t,double* out,
              int64_t n,int64_t size,cudaStream_t s) {
    spa_terms<<<(size+255)/256,256,0,s>>>(a,e,p,t,out,n,size);
}
