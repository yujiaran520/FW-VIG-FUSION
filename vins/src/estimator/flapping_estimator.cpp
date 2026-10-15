#include "estimator.h"
#include <algorithm>
#include <set>
#include <iomanip>
#include <limits>
#include "../utility/tic_toc.h"

namespace {
bool contains(const std::vector<double*> &v,double*p){return std::find(v.begin(),v.end(),p)!=v.end();}
flapping::V6 biasNoise(){flapping::V6 q;q<<ACC_W,GYR_W;return q;}
}
std::vector<double*> Estimator::flappingBlocks(int i) {
    std::vector<double*> blocks{para_Pose[i],para_SpeedBias[i],para_Flapping[i],para_Pose[i+1],para_SpeedBias[i+1],para_Flapping[i+1]};
    for(auto&r:flappingPreintegrations[i+1]->explicit_samples)blocks.push_back(r->latent_correction);
    return blocks;
}
void Estimator::prepareFlapping() {
    using namespace flapping;
    for(int j=1;j<=frame_count;++j)if(flappingPreintegrations[j]) {
        // Fixed whitening and linearization during one Ceres solve; no mutable Evaluate.
        flappingPreintegrations[j]->rebuild(Bas[j-1],Bgs[j-1],Eigen::Map<const V12>(para_Flapping[j-1]));
    }
    if(!last_marginalization_info && frame_count>0 && flappingPreintegrations[1])
        flappingPriorStd=coefficientPriorStd(flappingPreintegrations[1]->profile);
}
void Estimator::addFlappingFactors(ceres::Problem &problem) {
    using namespace flapping;
    std::set<double*> samples;
    for(int j=1;j<=frame_count;++j) {
        auto pre=flappingPreintegrations[j];
        if(!pre || !pre->valid)throw std::runtime_error("missing flapping preintegration interval");
        const V12 sigma=coefficientPriorStd(pre->profile);
        problem.AddResidualBlock(new MotionFactor(pre,biasNoise(),g,sigma),nullptr,flappingBlocks(j-1));
        for(auto&r:pre->explicit_samples) if(samples.insert(r->latent_correction).second && !contains(last_marginalization_parameter_blocks,r->latent_correction))
            problem.AddResidualBlock(new SamplePrior(r),nullptr,r->latent_correction);
    }
    if(!last_marginalization_info)
        problem.AddResidualBlock(new ceres::AutoDiffCostFunction<CoefficientPrior,12,12>(new CoefficientPrior{flappingPriorStd}),nullptr,para_Flapping[0]);
}
void Estimator::marginalizeFlapping(MarginalizationInfo *info) {
    using namespace flapping;
    auto pre=flappingPreintegrations[1];
    std::set<double*> surviving;
    for(int j=2;j<=frame_count;++j)if(flappingPreintegrations[j])for(auto&r:flappingPreintegrations[j]->explicit_samples)surviving.insert(r->latent_correction);
    const auto blocks=flappingBlocks(0);
    std::vector<int> drop{0,1,2};
    for(size_t b=6;b<blocks.size();++b)if(!surviving.count(blocks[b]))drop.push_back(b);
    info->addResidualBlockInfo(new ResidualBlockInfo(new MotionFactor(pre,biasNoise(),g,coefficientPriorStd(pre->profile)),nullptr,blocks,drop));
    for(auto&r:pre->explicit_samples)if(!contains(last_marginalization_parameter_blocks,r->latent_correction)) {
        std::vector<int>d;if(!surviving.count(r->latent_correction))d.push_back(0);
        info->addResidualBlockInfo(new ResidualBlockInfo(new SamplePrior(r),nullptr,{r->latent_correction},d));
    }
    if(!last_marginalization_info)
        info->addResidualBlockInfo(new ResidualBlockInfo(new ceres::AutoDiffCostFunction<CoefficientPrior,12,12>(new CoefficientPrior{flappingPriorStd}),nullptr,{para_Flapping[0]},{0}));
}
void Estimator::shiftFlappingAddresses(std::unordered_map<long,double*> &shift) {
    for(int i=1;i<=WINDOW_SIZE;++i)shift[reinterpret_cast<long>(para_Flapping[i])]=para_Flapping[i-1];
    for(auto&r:flappingPriorSamples)shift[reinterpret_cast<long>(r->latent_correction)]=r->latent_correction;
    for(int j=1;j<=frame_count;++j)if(flappingPreintegrations[j])for(auto&r:flappingPreintegrations[j]->explicit_samples)shift[reinterpret_cast<long>(r->latent_correction)]=r->latent_correction;
}
void Estimator::retainFlappingPrior() {
    auto held=flappingPriorSamples;flappingPriorSamples.clear();
    for(int j=1;j<=frame_count;++j)if(flappingPreintegrations[j])for(auto&r:flappingPreintegrations[j]->explicit_samples)held.push_back(r);
    std::set<double*>seen;
    for(auto&r:held)if(contains(last_marginalization_parameter_blocks,r->latent_correction)&&seen.insert(r->latent_correction).second)flappingPriorSamples.push_back(r);
}

void Estimator::writeInitialSeed() {
    if(!MECHANISM_DIAGNOSTICS)return;
    if(!initialSeedDiagnostics.is_open()) {
        initialSeedDiagnostics.open(OUTPUT_FOLDER+"/initial_seed.csv");
        initialFeatureDiagnostics.open(OUTPUT_FOLDER+"/initial_features.csv");
        if(!initialSeedDiagnostics || !initialFeatureDiagnostics)throw std::runtime_error("cannot open initialization mechanism diagnostics");
        initialSeedDiagnostics<<"segment,image_time,index,frame_time,px,py,pz,qw,qx,qy,qz,vx,vy,vz,bax,bay,baz,bgx,bgy,bgz,gx,gy,gz,td\n";
        initialFeatureDiagnostics<<"segment,image_time,id,start_frame,observation,depth,px,py,pz,u,v,du,dv\n";
        initialSeedDiagnostics<<std::setprecision(17);initialFeatureDiagnostics<<std::setprecision(17);
    }
    for(int i=0;i<=frame_count;++i) {
        const Eigen::Quaterniond q(Rs[i]);
        initialSeedDiagnostics<<diagnosticsSegment<<','<<Headers[frame_count]<<','<<i<<','<<Headers[i];
        for(const auto &v:{Ps[i],Eigen::Vector3d(q.w(),q.x(),q.y())})for(int a=0;a<3;++a)initialSeedDiagnostics<<','<<v[a];
        initialSeedDiagnostics<<','<<q.z();
        for(const auto &v:{Vs[i],Bas[i],Bgs[i],g})for(int a=0;a<3;++a)initialSeedDiagnostics<<','<<v[a];
        initialSeedDiagnostics<<','<<td<<'\n';
    }
    for(const auto &feature:f_manager.feature) {
        int index=0;
        for(const auto &observation:feature.feature_per_frame) {
            initialFeatureDiagnostics<<diagnosticsSegment<<','<<Headers[frame_count]<<','<<feature.feature_id<<','<<feature.start_frame<<','<<index++<<','<<feature.estimated_depth;
            for(int a=0;a<3;++a)initialFeatureDiagnostics<<','<<observation.point[a];
            initialFeatureDiagnostics<<','<<observation.uv.x()<<','<<observation.uv.y()<<','<<observation.velocity.x()<<','<<observation.velocity.y()<<'\n';
        }
    }
    initialSeedDiagnostics.flush();initialFeatureDiagnostics.flush();
}

void Estimator::writeMechanismDiagnostics(ceres::Problem &problem,const ceres::Solver::Summary &summary,
                                         double buildMs,double solverMs,double backendMs) {
    if(!MECHANISM_DIAGNOSTICS)return;
    const double time=Headers[frame_count];
    if(lastMechanismTime>=0. && time>=lastMechanismTime && time-lastMechanismTime<1.)return;
    lastMechanismTime=time;
    TicToc timer;
    if(!mechanismDiagnostics.is_open()) {
        mechanismDiagnostics.open(OUTPUT_FOLDER+"/mechanism_diagnostics.csv");
        if(!mechanismDiagnostics)throw std::runtime_error("cannot open mechanism diagnostics");
        mechanismDiagnostics<<"segment,image_time,flapping_enabled,marginalization_flag,shared_boundary_samples,solver_state,factor_build_ms,solver_ms,postsolve_sync_ms,optimization_before_marginalization_ms,iterations,termination_type,initial_cost,final_cost,imu_cost,imu_residuals,visual_cost,visual_residuals,sample_prior_cost,sample_prior_residuals,coefficient_prior_cost,coefficient_prior_residuals,marginal_prior_cost,marginal_prior_residuals,active_frequency_hz,periodic_acc_rms,periodic_gyr_rms,latent_acc_rms,latent_gyr_rms,ba_norm,bg_norm,speed_norm,information_valid,information_min,information_median,information_max";
        for(const char *prefix:{"normal_cov","effective_cov"})for(int a=0;a<9;++a)mechanismDiagnostics<<','<<prefix<<'_'<<a;
        mechanismDiagnostics<<",diagnostic_ms,solver_message\n"<<std::setprecision(17);
    }
    std::vector<ceres::ResidualBlockId> blocks;problem.GetResidualBlocks(&blocks);
    std::vector<ceres::ResidualBlockId> groups[5];int counts[5]={};
    for(auto block:blocks) {
        const auto *cost=problem.GetCostFunctionForResidualBlock(block);int group=-1;
        if(dynamic_cast<const MarginalizationFactor*>(cost))group=4;
        else if(dynamic_cast<const IMUFactor*>(cost) || dynamic_cast<const flapping::MotionFactor*>(cost))group=0;
        else if(dynamic_cast<const flapping::SamplePrior*>(cost))group=2;
        else if(cost->num_residuals()==2)group=1;
        else if(cost->num_residuals()==12 && cost->parameter_block_sizes().size()==1 && cost->parameter_block_sizes()[0]==12)group=3;
        if(group>=0){groups[group].push_back(block);counts[group]+=cost->num_residuals();}
    }
    double costs[5]={};
    for(int group=0;group<5;++group)if(!groups[group].empty()) {
        ceres::Problem::EvaluateOptions evaluation;evaluation.residual_blocks=groups[group];evaluation.apply_loss_function=true;
        if(!problem.Evaluate(evaluation,&costs[group],nullptr,nullptr,nullptr))costs[group]=std::numeric_limits<double>::quiet_NaN();
    }
    flapping::LocalMotionInformation information;
    double frequency=0.,periodicAcc=0.,periodicGyr=0.,latentAcc=0.,latentGyr=0.;
    const auto pre=flappingPreintegrations[frame_count];
    if(flapping::options.enabled && pre && pre->valid) {
        information=flapping::localMotionInformation(*pre,flapping::coefficientPriorStd(pre->profile));
        frequency=pre->profile.frequency;
        std::set<const flapping::Raw*> seen;int n=0;
        for(const auto &endpoint:pre->samples)for(const auto &raw:endpoint.raw)if(raw && seen.insert(raw.get()).second) {
            const flapping::V6 periodic=flapping::basis(frequency,raw->time-pre->samples.front().time)*Eigen::Map<const flapping::V12>(para_Flapping[frame_count-1]);
            const Eigen::Map<const flapping::V6> latent(raw->latent_correction);
            periodicAcc+=periodic.head<3>().squaredNorm();periodicGyr+=periodic.tail<3>().squaredNorm();
            latentAcc+=latent.head<3>().squaredNorm();latentGyr+=latent.tail<3>().squaredNorm();++n;
        }
        if(n){periodicAcc=std::sqrt(periodicAcc/n);periodicGyr=std::sqrt(periodicGyr/n);latentAcc=std::sqrt(latentAcc/n);latentGyr=std::sqrt(latentGyr/n);}
    } else if(pre_integrations[frame_count]) {
        const auto &covariance=pre_integrations[frame_count]->covariance;
        const int indices[9]={0,1,2,3,4,5,6,7,8};
        for(int i=0;i<9;++i)for(int j=0;j<9;++j)information.normal(i,j)=covariance(indices[i],indices[j]);
        information.effective=information.normal;information.retained.setOnes();information.valid=true;
    }
    mechanismDiagnostics<<diagnosticsSegment<<','<<time<<','<<flapping::options.enabled<<','<<marginalization_flag<<','<<flapping::options.shared_boundary_samples<<','<<(solver_flag==NON_LINEAR)<<','<<buildMs<<','<<solverMs<<','<<std::max(0.,backendMs-buildMs-solverMs)<<','<<backendMs<<','<<summary.iterations.size()<<','<<static_cast<int>(summary.termination_type)<<','<<summary.initial_cost<<','<<summary.final_cost;
    for(int group=0;group<5;++group)mechanismDiagnostics<<','<<costs[group]<<','<<counts[group];
    mechanismDiagnostics<<','<<frequency<<','<<periodicAcc<<','<<periodicGyr<<','<<latentAcc<<','<<latentGyr<<','<<Bas[frame_count].norm()<<','<<Bgs[frame_count].norm()<<','<<Vs[frame_count].norm()<<','<<information.valid;
    for(int index:{0,4,8})mechanismDiagnostics<<','<<(information.valid ? information.retained[index] : std::numeric_limits<double>::quiet_NaN());
    for(const auto *matrix:{&information.normal,&information.effective})for(int a=0;a<9;++a)mechanismDiagnostics<<','<<(*matrix)(a,a);
    std::string message=summary.message;
    std::replace(message.begin(),message.end(),'"','\'');std::replace(message.begin(),message.end(),'\n',' ');
    mechanismDiagnostics<<','<<timer.toc()<<",\""<<message<<"\"\n";mechanismDiagnostics.flush();
}
