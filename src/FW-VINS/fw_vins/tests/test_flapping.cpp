#include "../src/factor/flapping_factor.h"
#include <chrono>
#include <iostream>
#include <stdexcept>
#include <random>
#include <limits>
using namespace flapping;
void require(bool yes,const char*message){if(!yes)throw std::runtime_error(message);}
std::shared_ptr<Raw> sample(double t,int k) {
    auto r=std::make_shared<Raw>();r->time=t;
    r->value<<.4*std::sin(k*.3),-.2*std::cos(k*.7),9.8+.5*std::cos(k*.2),.3,-.4,.2;
    r->variance<<.04,.05,.06,.0004,.0005,.0006;return r;
}
Eigen::Matrix<double,9,1> difference(const Preintegration&a,const Preintegration&b,double scale) {
    Eigen::Matrix<double,9,1>d;d<<a.dp-b.dp,log(b.dq.conjugate()*a.dq),a.dv-b.dv;return d/scale;
}
int main() {
    try {
        options=Options();options.enabled=true;
        options.validate();
        auto invalidOptions = [](const Options &o) {
            try { o.validate(); } catch (const std::runtime_error &) { return true; }
            return false;
        };
        auto invalid=options;invalid.frequency_hz=-1.;require(invalidOptions(invalid),"negative frequency accepted");
        invalid=options;invalid.frequency_hz=31.;require(invalidOptions(invalid),"fixed frequency outside bounds accepted");
        invalid=options;invalid.observer_window_s=0.;require(invalidOptions(invalid),"zero observer window accepted");
        invalid=options;invalid.clipping_limits[0]=-1.;require(invalidOptions(invalid),"negative clipping limit accepted");
        invalid=options;invalid.clipping_excess_prior_scale=0.;require(invalidOptions(invalid),"zero excess prior scale accepted");
        invalid=options;invalid.nuisance_fraction=.5;require(invalidOptions(invalid),"invalid nuisance fraction accepted");
        invalid=options;invalid.frequency_hz=std::numeric_limits<double>::quiet_NaN();require(invalidOptions(invalid),"nonfinite frequency accepted");
        Profile profile;profile.frequency=17.3;profile.confidence=1.;profile.amplitude.setOnes();
        V12 z;for(int a=0;a<12;++a)z[a]=.01*std::sin(a);
        const Eigen::Vector3d ba(.01,.02,.03),bg(.001,-.002,.003);
        std::vector<std::shared_ptr<Raw>>raw;for(int k=0;k<=12;++k)raw.push_back(sample(.005*k,k));
        std::vector<Endpoint>es{interpolate(raw[0],raw[1],.002)};
        for(int k=1;k<12;++k)es.push_back(endpoint(raw[k]));
        es.push_back(interpolate(raw[11],raw[12],.058));
        auto integrate=[&](Eigen::Vector3d a,Eigen::Vector3d g,V12 c){Preintegration p(es[0],profile,a,g,c);for(size_t k=1;k<es.size();++k)p.append(es[k]);p.linearize();return p;};
        auto p=integrate(ba,bg,z);double worst=0.;const double eps=1e-6;
        for(int a=0;a<18;++a) {
            auto bp=ba,bm=ba,gp=bg,gm=bg;auto zp=z,zm=z;
            if(a<3){bp[a]+=eps;bm[a]-=eps;}else if(a<6){gp[a-3]+=eps;gm[a-3]-=eps;}else{zp[a-6]+=eps;zm[a-6]-=eps;}
            const auto plus=integrate(bp,gp,zp),minus=integrate(bm,gm,zm);
            worst=std::max(worst,(difference(plus,minus,2.*eps)-p.jacobian.col(a)).cwiseAbs().maxCoeff());
        }
        require(worst<2e-7,"preintegration coefficient/bias Jacobian mismatch");
        double boundaryWorst=0.;
        for(size_t b=0;b<p.explicit_samples.size();++b)for(int a=0;a<6;++a) {
            p.explicit_samples[b]->latent_correction[a]=eps;const auto plus=integrate(ba,bg,z);
            p.explicit_samples[b]->latent_correction[a]=-eps;const auto minus=integrate(ba,bg,z);
            p.explicit_samples[b]->latent_correction[a]=0.;
            boundaryWorst=std::max(boundaryWorst,(difference(plus,minus,2.*eps)-p.sample_jacobians[b].col(a)).cwiseAbs().maxCoeff());
        }
        require(boundaryWorst<2e-7,"shared boundary Jacobian mismatch");
        const auto sharedInformation=localMotionInformation(p,coefficientPriorStd(p.profile));
        require(sharedInformation.valid && sharedInformation.retained.minCoeff()>0.,"invalid local information proxy");
        require(sharedInformation.retained.minCoeff()<1.,"periodic prior did not relax any motion direction");
        options.shared_boundary_samples=false;
        const auto independent=integrate(ba,bg,z);
        require(independent.explicit_samples.empty(),"normal boundary sharing ablation kept latent blocks");
        require((independent.covariance-sharedInformation.normal).norm()<1e-12,"boundary noise marginalization covariance mismatch");
        require(difference(independent,p,1.).norm()<1e-12,"boundary sharing ablation changed nominal input");
        raw[0]->clipped[0]=1;
        const auto clippedBoundary=integrate(ba,bg,z);
        require(!clippedBoundary.explicit_samples.empty(),"boundary ablation removed censored sample variable");
        raw[0]->clipped[0]=0;options.shared_boundary_samples=true;
        auto scalar=std::make_shared<Raw>();scalar->time=0.;scalar->value.setZero();scalar->variance.setOnes();
        Profile no;Preintegration s(endpoint(scalar),no,Eigen::Vector3d::Zero(),Eigen::Vector3d::Zero(),V12::Zero());
        for(int k=1;k<=100;++k){auto r=std::make_shared<Raw>();r->time=.005*k;r->value.setZero();r->variance.setOnes();s.append(endpoint(r));}
        s.linearize();require(std::abs(s.covariance(6,6)-.005*.005*99.5-1e-10*.5)<1e-12,"shared trapezoid variance mismatch");
        std::mt19937 gen(20261012);std::normal_distribution<double>normal;
        double sum=0.,sum2=0.;
        for(int trial=0;trial<10000;++trial) {
            double velocity=0.;
            for(int k=0;k<=100;++k)velocity+=.005*((k==0||k==100)?.5:1.)*normal(gen);
            sum+=velocity;sum2+=velocity*velocity;
        }
        const double empirical=sum2/10000.-std::pow(sum/10000.,2);
        require(std::abs(empirical/s.covariance(6,6)-1.)<.05,"Monte Carlo shared sample covariance failed");
        Observer observer;V6 noise=V6::Constant(.01);
        for(int k=0;k<1400;++k){const double t=k*.005;V6 y=V6::Zero();y[0]=std::sin(2.*3.141592653589793*18.*t);y[3]=.1*std::cos(2.*3.141592653589793*18.*t);observer.observe(t,y,noise,false);observer.update();}
        require(std::abs(observer.profile().frequency-18.)<.5,"signed-axis spectral tracker failed");
        require(!observer.observe(6.995,V6::Zero(),noise,false),"duplicate timestamp accepted");
        // Actual FWAF SI thresholds: signed classification and per-axis conflict guard.
        const Options savedOptions=options;
        options.clipping_limits<<39.226600646972656,39.226600646972656,39.226600646972656,
            17.453292846679688,17.453292846679688,17.453292846679688;
        Observer rangeObserver;
        auto positive=rangeObserver.observe(0.,options.clipping_limits,noise,false);
        auto negative=rangeObserver.observe(.005,-options.clipping_limits,noise,false);
        for(int axis=0;axis<6;++axis)
            require(positive->clipped[axis]==1 && negative->clipped[axis]==-1,"FWAF signed SI platform classification failed");
        V6 conflict=V6::Zero();conflict[1]=-46.1640947119775;
        auto over=rangeObserver.observe(.01,conflict,noise,false);
        require(over->clipped[1]==0 && rangeObserver.profile().range_conflicts==1,"FWAF static overshoot guard failed");
        V6 after=V6::Zero();after[0]=options.clipping_limits[0];after[1]=-options.clipping_limits[1];
        auto guarded=rangeObserver.observe(.015,after,noise,false);
        require(guarded->clipped[0]==1 && guarded->clipped[1]==0,"range conflict did not disable only the affected axis");
        require(negative->clipped[1]==-1,"range conflict unexpectedly changed historical sample classification");
        rangeObserver.reset();
        auto restarted=rangeObserver.observe(.02,after,noise,false);
        require(restarted->clipped[1]==-1 && rangeObserver.profile().range_conflicts==0,"range guard reset failed");
        options=savedOptions;
        auto clipped=sample(0.,0);clipped->clipped[0]=1;options.clipping_limits[0]=40.;
        SamplePrior prior(clipped);double e[6]={-5.,0.,0.,0.,0.,0.},res[12],der[72];const double*params[]={e};double*js[]={der};
        prior.Evaluate(params,res,js);
        e[0]+=eps;double rp[12];prior.Evaluate(params,rp,nullptr);e[0]-=2*eps;double rm[12];prior.Evaluate(params,rm,nullptr);e[0]+=eps;
        require(std::isfinite(res[6])&&std::abs((rp[6]-rm[6])/(2*eps)-der[36])<1e-6,"censored tail derivative failed");
        require(std::isfinite(logPhi(-1000.)),"extreme censored tail overflow");
        auto pp=std::make_shared<Preintegration>(p);
        V6 bw=V6::Constant(.01);V12 sig=V12::Constant(.1);
        MotionFactor factor(pp,bw,Eigen::Vector3d(0.,0.,9.81),sig);
        std::vector<std::vector<double>>storage;for(int n:factor.parameter_block_sizes())storage.emplace_back(n,0.);
        for(int b:{0,3}) {const auto q=exp(Eigen::Vector3d(.2+b*.1,-.1,.3));Eigen::Map<Eigen::Quaterniond>(storage[b].data()+3)=q;}
        storage[3][0]=.2;storage[4][2]=.1;
        std::vector<const double*>par;std::vector<double*>jac;std::vector<std::vector<double>>jstorage;
        for(auto&v:storage)par.push_back(v.data());
        for(int n:factor.parameter_block_sizes())jstorage.emplace_back(27*n,0.);
        for(auto&v:jstorage)jac.push_back(v.data());
        double rr[27];factor.Evaluate(par.data(),rr,jac.data());double factorWorst=0.;
        for(size_t b=0;b<storage.size();++b) {
            const int size=storage[b].size(),local=(b==0||b==3)?6:size;
            const auto old=storage[b];
            for(int a=0;a<local;++a) {
                double plus[27],minus[27];
                if((b==0||b==3)&&a>=3){Eigen::Vector3d d=Eigen::Vector3d::Zero();d[a-3]=eps;const Eigen::Quaterniond q=Eigen::Map<const Eigen::Quaterniond>(old.data()+3);Eigen::Map<Eigen::Quaterniond>(storage[b].data()+3)=q*exp(d);factor.Evaluate(par.data(),plus,nullptr);Eigen::Map<Eigen::Quaterniond>(storage[b].data()+3)=q*exp(-d);factor.Evaluate(par.data(),minus,nullptr);}
                else{storage[b][a]=old[a]+eps;factor.Evaluate(par.data(),plus,nullptr);storage[b][a]=old[a]-eps;factor.Evaluate(par.data(),minus,nullptr);}
                storage[b]=old;
                for(int r=0;r<27;++r)factorWorst=std::max(factorWorst,std::abs((plus[r]-minus[r])/(2*eps)-jstorage[b][r*size+a]));
            }
        }
        require(factorWorst<1e-4,"motion factor right-local Jacobian mismatch");
        // Joint censored graph: fixed synthetic visual states, clipped x input.
        // No platform-value equality factor is added. Known motion should recover
        // the weighted missing input, not merely return the clipping threshold.
        options.clipping_limits[0]=1.;options.clipping_excess_prior_scale=.5;
        auto cr=sample(0.,0);cr->value<<1.,0.,9.81,0.,0.,0.;cr->clipped[0]=1;
        auto cp=std::make_shared<Preintegration>(endpoint(cr),Profile(),Eigen::Vector3d::Zero(),Eigen::Vector3d::Zero(),V12::Zero());
        for(int k=1;k<=10;++k){auto r=std::make_shared<Raw>(*cr);r->time=.01*k;cp->append(endpoint(r));}
        cp->linearize();
        double pose0[7]={0.,0.,0.,0.,0.,0.,1.},pose1[7]={.01,0.,0.,0.,0.,0.,1.};
        double sb0[9]={},sb1[9]={.2,0.,0.,0.,0.,0.,0.,0.,0.},z0[12]={},z1[12]={};
        std::vector<double*>cb{pose0,sb0,z0,pose1,sb1,z1};
        for(auto&r:cp->explicit_samples)cb.push_back(r->latent_correction);
        ceres::Problem problem;
        problem.AddResidualBlock(new MotionFactor(cp,bw,Eigen::Vector3d(0.,0.,9.81),sig),nullptr,cb);
        for(size_t i=0;i<6;++i)problem.SetParameterBlockConstant(cb[i]);
        for(auto&r:cp->explicit_samples)problem.AddResidualBlock(new SamplePrior(r),nullptr,r->latent_correction);
        ceres::Solver::Options solve;solve.max_num_iterations=50;solve.linear_solver_type=ceres::DENSE_QR;
        ceres::Solver::Summary summary;ceres::Solve(solve,&problem,&summary);
        require(summary.IsSolutionUsable(),"synthetic censored graph solver failure");
        cp->dirty=true;cp->linearize();
        require(std::abs(cp->dv.x()-.2)<.002,"joint censored graph did not recover weighted missing input");
        // Test mixed normal/clipped raw axes across an actual relinearization.
        cr->latent_correction[1]=.1;cp->dirty=true;cp->linearize();const auto original=*cp;
        cr->latent_correction[1]+=.000001;cp->dirty=true;cp->linearize();
        const auto sensitivity=difference(*cp,original,.000001);
        const auto found=std::find(original.explicit_samples.begin(),original.explicit_samples.end(),cr)-original.explicit_samples.begin();
        require((sensitivity-original.sample_jacobians[found].col(1)).norm()<1e-6,"mixed clipped sample relinearization failed");
        const auto begin=std::chrono::steady_clock::now();
        for(int k=0;k<500;++k){pp->dirty=true;pp->linearize();factor.Evaluate(par.data(),rr,jac.data());}
        const double ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-begin).count()/500.;
        std::cout<<"PASS preintegration="<<worst<<" boundary="<<boundaryWorst<<" factor="<<factorWorst<<" frequency="<<observer.profile().frequency<<" benchmark_ms="<<ms<<"\n";
    }catch(const std::exception&e){std::cerr<<e.what()<<"\n";return 1;}
}
