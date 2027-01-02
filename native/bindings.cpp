#include <ATen/ATen.h>
#include <ATen/core/grad_mode.h>
#include <torch/csrc/utils/pybind.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>
#include <limits>

using at::Tensor;
namespace py = pybind11;
void unpack_cuda(const uint8_t*,double*,int64_t,int,bool,cudaStream_t);
void normalize_cuda(double*,int64_t,int,double,cudaStream_t);
void ss_cuda(const double*,const double*,double*,int64_t,int,cudaStream_t);

void firth_cuda(const double*,const double*,double*,int64_t,int64_t,cudaStream_t);
void spa_cuda(const double*,const double*,const double*,const double*,double*,int64_t,int64_t,cudaStream_t);
namespace {
void check(const Tensor& x, int rank, const Tensor& like) {
    TORCH_CHECK(x.is_cuda() && x.device()==like.device() &&
                x.scalar_type()==at::kDouble && x.dim()==rank &&
                x.layout()==at::kStrided && x.numel()>0 && !x.requires_grad(),
                "Expected nonempty FP64 CUDA tensors on one device without gradients");
}

Tensor decode(const Tensor& packed, int64_t n, bool flip) {
    TORCH_CHECK(packed.is_cuda() && packed.scalar_type()==at::kByte &&
        packed.dim()==2 && packed.is_contiguous() && packed.size(0)>0 &&
        packed.size(0)<=INT_MAX && n>0 && packed.size(1)==(n-1)/4+1,
        "Expected contiguous uint8 CUDA BED bytes [variants,ceil(samples/4)]");
    c10::cuda::CUDAGuard guard(packed.device());
    auto out=at::empty({packed.size(0),n},packed.options().dtype(at::kDouble));
    unpack_cuda(packed.data_ptr<uint8_t>(),out.data_ptr<double>(),n,packed.size(0),
                flip,c10::cuda::getCurrentCUDAStream());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out.t();
}

Tensor project(const Tensor& x, const Tensor& q, bool normalize) {
    TORCH_CHECK(q.size(0)==x.size(0) && q.size(1)<x.size(0) && x.size(1)<=INT_MAX,
                "Invalid covariate basis or block dimensions");
    // Use ATen's CUDA GEMM and keep samples contiguous within each marker.
    auto coeff=at::mm(x.t(),q);
    auto xt=at::addmm(x.t(),coeff,q.t(),1.,-1.).contiguous();
    if (normalize) {
        normalize_cuda(xt.data_ptr<double>(),x.size(0),x.size(1),x.size(0)-q.size(1),
                       c10::cuda::getCurrentCUDAStream());
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return xt.t();
}

Tensor sums(const Tensor& x, const Tensor& wt={}) {
    TORCH_CHECK(x.size(1)<=INT_MAX,"Too many markers in one block");
    auto xt=x.t().contiguous();
    auto w=wt.defined()?wt.contiguous():Tensor();
    auto out=at::empty({x.size(1)},x.options());
    ss_cuda(xt.data_ptr<double>(),w.defined()?w.data_ptr<double>():nullptr,
            out.data_ptr<double>(),x.size(0),x.size(1),c10::cuda::getCurrentCUDAStream());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

Tensor ridge_block(const Tensor& input,const Tensor& q,const Tensor& y,
                   const Tensor& penalties,int64_t folds) {
    check(input,2,input); check(q,2,input); check(y,2,input); check(penalties,3,input);
    const auto n=input.size(0), m=input.size(1), k=penalties.size(0), traits=y.size(1);
    TORCH_CHECK(n==y.size(0) && folds>=2 && folds<=n/2 &&
                penalties.size(1)==m && penalties.size(2)==m,"Invalid folds or tensor dimensions");
    c10::cuda::CUDAGuard guard(input.device());
    auto x=project(input,q,true);
    auto gram=at::zeros({m,m},x.options());
    auto rhs=at::mm(x.t(),y);
    auto out=at::empty({n,k*traits},x.options());
    const int64_t len=n/folds;
    std::vector<Tensor> parts;
    for (int64_t i=0;i<folds;i++) {
        auto xi=x.slice(0,i*len,i+1==folds?n:(i+1)*len);
        parts.push_back(at::mm(xi.t(),xi));
        gram.add_(parts.back());
    }
    for (int64_t i=0;i<folds;i++) {
        auto start=i*len, stop=i+1==folds?n:(i+1)*len;
        auto xi=x.slice(0,start,stop);
        auto a=penalties+(gram-parts[i]);
        auto b=(rhs-at::mm(xi.t(),y.slice(0,start,stop))).expand({k,m,traits});
        auto beta=at::linalg_solve(a,b).permute({1,0,2}).reshape({m,k*traits});
        auto dest=out.slice(0,start,stop);
        at::mm_out(dest,xi,beta);
    }
    return out.view({n,k,traits}).permute({2,0,1});
}

std::tuple<Tensor,Tensor> qt_block(const Tensor& input,const Tensor& q,
                                  const Tensor& residual,const Tensor& scale,const Tensor& noise) {
    check(input,2,input); check(q,2,input); check(residual,2,input);
    check(scale,1,input); check(noise,1,input);
    TORCH_CHECK(residual.size(0)==input.size(0) && residual.size(1)==scale.numel() &&
                scale.numel()==noise.numel(),"QT dimensions disagree");
    c10::cuda::CUDAGuard guard(input.device());
    auto x=project(input,q,false);
    auto ss=sums(x);
    ss.masked_fill_(ss.lt(input.size(0)*1.e-18),NAN);
    return {at::mm(residual.t(),x)*scale.unsqueeze(1)/ss,(scale*noise).unsqueeze(1)/ss.sqrt()};
}

std::tuple<Tensor,Tensor> binary_block(const Tensor& x,const Tensor& err,const Tensor& wt,
                                      const Tensor& wc,const Tensor& inv) {
    check(x,2,x); check(err,1,x); check(wt,1,x); check(wc,2,x); check(inv,2,x);
    TORCH_CHECK(x.size(0)==err.numel() && x.size(0)==wt.numel() && x.size(0)==wc.size(0)
                && inv.size(0)==wc.size(1) && inv.size(1)==wc.size(1),"Binary dimensions disagree");
    c10::cuda::CUDAGuard guard(x.device());
    auto cross=at::mm(wc.t(),x);
    auto info=sums(x,wt)-(cross*at::mm(inv,cross)).sum(0);
    info.masked_fill_(info.le(wt.sum()*1.e-12),NAN);
    return {at::mv(x.t(),err),info};
}

Tensor logistic(const Tensor& x,const Tensor& y,const Tensor& offset,const Tensor& penalty) {
    check(x,2,x); check(y,1,x); check(offset,1,x); check(penalty,1,x);
    TORCH_CHECK(x.size(0)==y.numel() && y.numel()==offset.numel(),"Logistic dimensions disagree");
    c10::cuda::CUDAGuard guard(x.device());
    auto b=at::zeros({x.size(1),penalty.numel()},x.options());
    auto diag=at::diag_embed(penalty.unsqueeze(1).expand({-1,x.size(1)}));
    for (int i=0;i<50;i++) {
        auto eta=offset.unsqueeze(1)+at::mm(x,b);
        auto p=eta.sigmoid();
        auto score=at::mm(x.t(),y.unsqueeze(1)-p)-b*penalty;
        if (score.abs().max().item<double>()<1.e-7) return b;
        auto weight=(p*(-eta).sigmoid()).t();
        auto info=at::matmul(x.t(),weight.unsqueeze(-1)*x)+diag;
        auto step=at::linalg_solve(info,score.t().unsqueeze(-1)).squeeze(-1).t();
        step.div_((at::mm(x,step).abs().amax(0)/5.).clamp_min(1.));
        b.add_(step);
    }
    TORCH_CHECK(false,"Native logistic fit did not converge in 50 iterations");
}
#include "corrections.h"
} // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    using release = py::call_guard<py::gil_scoped_release>;
    m.def("firth_batch",&firth_batch,release(),"Full penalized likelihood ratio tests.");
    m.def("spa_batch",&spa_batch,release(),"Two-sided Bernoulli saddlepoint tests.");
    m.def("decode_bed",&decode,release(),"Decode packed BED bytes and mean-impute missing calls.");
    m.def("ridge_block",&ridge_block,release(),"Project, normalize and cross-fit all traits.");
    m.def("qt_block",&qt_block,release(),"Compute quantitative effect estimates and errors.");
    m.def("binary_block",&binary_block,release(),"Compute adjusted scores and information.");
    m.def("logistic",&logistic,release(),"Fit batched logistic ridge with offsets.");
}
