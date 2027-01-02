// Included inside the bindings translation unit's private namespace.
void validate_batch(const Tensor& c,const Tensor& g,const Tensor& y,const Tensor& e) {
    check(c,2,c); check(g,2,c); check(y,1,c); check(e,1,c);
    TORCH_CHECK(g.size(1)==c.size(0) && y.numel()==c.size(0) && e.numel()==y.numel()
                && g.numel()<=int64_t(INT_MAX)*256,"Correction dimensions disagree or batch too large");
}
Tensor bmv(const Tensor& x,const Tensor& b) {
    return at::bmm(x,b.unsqueeze(-1)).squeeze(-1);
}
struct Evaluation { Tensor ll,p,w,info; };
struct Fit { Tensor beta,ll,se,ok; };

Fit fit_firth(const Tensor& x,const Tensor& y,const Tensor& offset,Tensor b,bool fixed) {
    const auto k=b.size(1)-int(fixed);
    auto xt=x.transpose(1,2);
    auto evaluate=[&](const Tensor& beta) {
        auto e=(offset+bmv(x,beta)).contiguous();
        auto terms=at::empty({3,e.size(0),e.size(1)},e.options());
        firth_cuda(e.data_ptr<double>(),y.data_ptr<double>(),terms.data_ptr<double>(),
                   y.numel(),e.numel(),c10::cuda::getCurrentCUDAStream());
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        auto info=at::bmm(xt,x*terms[1].unsqueeze(-1));
        auto [sign,logdet]=at::linalg_slogdet(info);
        auto ll=terms[2].sum(1)+0.5*logdet;
        return Evaluation{ll.masked_fill(sign.le(0),-INFINITY),terms[0],terms[1],info};
    };
    auto done=at::zeros({x.size(0)},x.options().dtype(at::kBool));
    auto bad=done.clone();
    for(int it=0;it<100;++it) {
        auto v=evaluate(b);
        auto [inv,flag]=at::linalg_inv_ex(v.info);
        auto hat=v.w*(at::bmm(x,inv)*x).sum(-1);
        auto score=bmv(xt,y-v.p+hat*(0.5-v.p));
        // Use the full Jeffreys determinant even for the constrained null.
        auto [delta,flag2]=at::linalg_solve_ex(v.info.slice(1,0,k).slice(2,0,k),
                                               score.slice(1,0,k).unsqueeze(-1));
        auto step=delta.squeeze(-1);
        auto largest=step.abs().amax(1);
        bad=bad|flag.ne(0)|flag2.ne(0)|at::isfinite(v.ll+largest).logical_not();
        done=done|largest.lt(1.e-8);
        auto active=(bad|done).logical_not();
        if (!active.any().item<bool>() || it==99)
            return {b,v.ll,inv.select(1,-1).select(1,-1).sqrt(),done&bad.logical_not()};
        step=step/(largest/3.).clamp_min(1.).unsqueeze(1);
        for(int j=0;j<25;++j) {
            auto trial=b.clone();
            trial.slice(1,0,k).add_(step);
            auto accept=active & evaluate(trial).ll.ge(v.ll-1.e-9);
            b=at::where(accept.unsqueeze(1),trial,b);
            active=active & accept.logical_not();
            if(!active.any().item<bool>()) break;
            step.mul_(0.5);
        }
        bad=bad|active;
    }
    TORCH_CHECK(false,"Firth iteration limit");
}

Tensor firth_batch(const Tensor& c,const Tensor& g,const Tensor& y,const Tensor& offset,const Tensor& start) {
    validate_batch(c,g,y,offset); check(start,1,c);
    TORCH_CHECK(start.numel()==c.size(1),"Invalid Firth initial coefficients");
    c10::cuda::CUDAGuard guard(c.device());
    auto x=at::cat({c.expand({g.size(0),-1,-1}),g.unsqueeze(2)},2);
    auto b=at::cat({start,at::zeros({1},g.options())}).expand({g.size(0),-1}).clone();
    auto obs=y.contiguous();
    auto nullfit=fit_firth(x,obs,offset,b,true);
    auto fit=fit_firth(x,obs,offset,nullfit.beta,false);
    auto z=(2*(fit.ll-nullfit.ll)).clamp_min(0.).sqrt();
    auto lp=-(std::log(2.)+at::special_log_ndtr(-z))/std::log(10.);
    auto ok=fit.ok & nullfit.ok & fit.ll.ge(nullfit.ll-1.e-7);
    return at::stack({fit.beta.select(1,-1),fit.se,lp},1).masked_fill(ok.logical_not().unsqueeze(1),NAN);
}

Tensor spa_batch(const Tensor& c,const Tensor& g,const Tensor& y,const Tensor& predictor,bool sparse) {
    validate_batch(c,g,y,predictor);
    c10::cuda::CUDAGuard guard(c.device());
    auto eta=predictor.contiguous();
    auto p=eta.sigmoid(), wt=p*(-eta).sigmoid();
    auto wc=c*wt.unsqueeze(1);
    auto coef=at::linalg_solve(at::mm(c.t(),wc),at::mm(wc.t(),g.t()));
    auto x=g-at::mm(coef.t(),c.t());
    auto sd=at::mv(x.square(),wt).sqrt();
    x=x/sd.unsqueeze(1);
    auto z=at::mv(x,y-p), mass=at::zeros_like(z);
    if(sparse) {
        auto zero=g.eq(0);
        auto omit=zero & (2*zero.sum(1)).ge(g.size(1)).unsqueeze(1);
        mass=at::mv(x.square()*omit,wt);
        x=x.masked_fill(omit,0.);
    }
    auto target=z.abs(), base=at::softplus(eta,1,40);
    auto tail=[&](Tensor a) {
        a=a.contiguous();
        auto bound=at::mv(a.clamp_min(0.),1-p)-at::mv(a.clamp_max(0.),p);
        auto outside=mass.eq(0)&target.gt(bound+1.e-9);
        auto edge=mass.eq(0)&target.ge(bound-1.e-11);
        auto hi=target.clamp_min(1.),lo=at::zeros_like(hi),t=hi.clone();
        auto bracketed=at::zeros_like(edge), converged=edge;
        auto buf=at::empty({2,g.size(0),g.size(1)},g.options());
        Tensor h;
        for(int i=0;i<60;++i) {
            spa_cuda(a.data_ptr<double>(),eta.data_ptr<double>(),p.data_ptr<double>(),
                     t.data_ptr<double>(),buf.data_ptr<double>(),eta.numel(),g.numel(),
                     c10::cuda::getCurrentCUDAStream());
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            auto sums=buf.sum(2);
            auto err=sums[0]+mass*t-target;
            h=sums[1]+mass;
            converged=err.abs().lt(1.e-10)|edge;
            if(converged.all().item<bool>()) break;
            bracketed=bracketed|err.ge(0);
            hi=at::where(err.ge(0),t,hi);
            lo=at::where(err.lt(0),t,lo);
            auto step=t-err/h;
            step=at::where(step.gt(lo)&step.lt(hi),step,(lo+hi)/2.);
            t=at::where(converged,t,at::where(bracketed,step,t*2));
        }
        auto u=t.unsqueeze(1)*a;
        auto cumulant=(at::softplus(eta+u,1,40)-base-p*u).sum(1)+0.5*mass*t.square();
        auto w=(2*(t*target-cumulant)).sqrt(), v=t*h.sqrt();
        auto lp=at::special_log_ndtr(-w-(v/w).log()/w);
        auto boundary=(-at::softplus(-a.sign()*eta,1,40)).masked_fill(a.eq(0),0.).sum(1);
        return at::where(edge,boundary,lp).masked_fill(converged.logical_not(),NAN)
                .masked_fill(outside,-INFINITY);
    };
    auto lp=at::logaddexp(tail(x),tail(-x)).clamp_max(0.);
    lp=at::where(target.lt(1.e-4),std::log(2.)+at::special_log_ndtr(-target),lp);
    auto logtail=lp-std::log(2.), u=(-2*logtail).sqrt();
    for(int i=0;i<7;++i) {
        auto sf=at::special_log_ndtr(-u);
        u=u+(sf-logtail)*(sf+0.5*u.square()+0.9189385332046727).exp();
    }
    return at::stack({z.sign()*u/sd,1./sd,-lp/std::log(10.)},1);
}
