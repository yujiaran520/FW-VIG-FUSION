// GPL-3.0: audited production port of BurhanMuhyiddin StructurelessVIBA::optimize.
// All valid co-visible pairs + fixed-world-gravity IMU graph, DOGLEG/SPARSE_SCHUR.
// This replaces, not wraps, the former independent VI-BA implementation.
#include "structureless_internal.h"
#include "thirdparty_viba_factors.h"
#include <algorithm>
#include <cmath>

namespace structureless {
namespace {
struct Pair {int i,j;Eigen::Vector3d a,b;};
std::vector<Pair> allPairs(const Input &in,const Options &o,const Result &r) {
    std::vector<Pair> pairs;
    // Preserve frame-pair ordering in the upstream graph; no old top-K pair
    // selector, propagated bearing variance or per-track 1/sqrt(K) weighting.
    for(size_t i=0;i+1<in.times.size();++i)for(size_t j=i+1;j<in.times.size();++j) {
        const auto &si=r.states[i],&sj=r.states[j];
        if((si.position()+si.rotation()*in.camera_translation-sj.position()-sj.rotation()*in.camera_translation).norm()<o.min_baseline_m)continue;
        for(const auto &track:in.tracks) {
            const Observation *a=nullptr,*b=nullptr;
            for(const auto &ob:track.observations){if(ob.frame==int(i))a=&ob;if(ob.frame==int(j))b=&ob;}
            if(!a || !b)continue;
            const Eigen::Vector3d u=si.rotation()*(in.camera_rotation*a->point.normalized());
            const Eigen::Vector3d v=sj.rotation()*(in.camera_rotation*b->point.normalized());
            if(u.cross(v).norm()<o.min_parallax_px/in.focal_length)continue;
            pairs.push_back({int(i),int(j),a->point,b->point}); // upstream raw [x,y,1] rays
        }
    }
    return pairs;
}
void alignGravity(Result &r) {
    Eigen::Matrix3d align=Eigen::Quaterniond::FromTwoVectors(r.gravity,Eigen::Vector3d::UnitZ()).toRotationMatrix();
    const double yaw=std::atan2(align(1,0),align(0,0));
    align=Eigen::AngleAxisd(-yaw,Eigen::Vector3d::UnitZ()).toRotationMatrix()*align;
    for(auto &s:r.states) {
        Eigen::Map<Eigen::Vector3d>(s.p.data())=align*s.position();
        Eigen::Map<Eigen::Vector3d>(s.sb.data())=align*s.velocity();
        Eigen::Map<Eigen::Quaterniond>(s.q.data())=Eigen::Quaterniond(align)*s.rotation();
    }
    r.gravity=Eigen::Vector3d(0.,0.,r.gravity.norm());
}
}

bool refine(const Input &in,const Options &o,Preintegrations &pre,Result &r) {
    r.stage="thirdparty_viba";
    const auto begin=Clock::now();
    // Record rejected-path cost too. Input/preintegrations remain private copies.
    struct Timer {Result &r;Clock::time_point start;~Timer(){r.refinement_ms=milliseconds(start);}} timer{r,begin};
    if(r.states.size()!=in.times.size() || pre.size()+1!=r.states.size())return fail(r,"invalid_refinement_dimensions");
    alignGravity(r);
    const auto pairs=allPairs(in,o,r);r.pairs=pairs.size();
    if(r.pairs<o.min_tracks)return fail(r,"insufficient_metric_visual_pairs");
    const auto first_rotation=r.states.front().rotation().toRotationMatrix();
    if(std::abs(first_rotation(2,0))>.9999)return fail(r,"yaw_gauge_chart_singular");
    const double fixed_yaw=std::atan2(first_rotation(1,0),first_rotation(0,0));
    double solver_seconds=0.;
    const int passes=o.refine?o.relinearizations+1:1;
    for(int pass=0;pass<passes;++pass) {
        ceres::Problem problem;
        for(size_t k=0;k<r.states.size();++k) {
            auto &s=r.states[k];problem.AddParameterBlock(s.p.data(),3);
            if(k==0)problem.AddParameterBlock(s.q.data(),4,
                new ceres::AutoDiffLocalParameterization<FixedYawQuaternionPlus,4,2>(new FixedYawQuaternionPlus{fixed_yaw}));
            else problem.AddParameterBlock(s.q.data(),4,new ceres::EigenQuaternionParameterization);
            problem.AddParameterBlock(s.sb.data(),9);
        }
        problem.SetParameterBlockConstant(r.states.front().p.data());
        std::vector<ThirdpartyImuFactor> imu_factors;
        std::vector<ThirdpartyEpipolarFactor> visual_factors;
        std::vector<ceres::ResidualBlockId> blocks;
        for(size_t k=0;k<pre.size();++k) {
            pre[k]->repropagate(r.states[k].ba(),r.states[k].bg());
            imu_factors.emplace_back(*pre[k],in.gravity_norm);
            auto &a=r.states[k],&b=r.states[k+1];
            blocks.push_back(problem.AddResidualBlock(
                new ceres::AutoDiffCostFunction<ThirdpartyImuFactor,15,3,4,9,3,4,9>(new ThirdpartyImuFactor(imu_factors.back())),
                nullptr,a.p.data(),a.q.data(),a.sb.data(),b.p.data(),b.q.data(),b.sb.data()));
        }
        for(const auto &pair:pairs) {
            visual_factors.push_back({pair.a,pair.b,in.camera_translation,Eigen::Quaterniond(in.camera_rotation),in.focal_length/o.pixel_sigma});
            auto &a=r.states[pair.i],&b=r.states[pair.j];
            blocks.push_back(problem.AddResidualBlock(
                new ceres::AutoDiffCostFunction<ThirdpartyEpipolarFactor,1,3,4,3,4>(new ThirdpartyEpipolarFactor(visual_factors.back())),
                new ceres::HuberLoss(o.huber_sigma),a.p.data(),a.q.data(),b.p.data(),b.q.data()));
        }
        if(o.refine && pass+1<passes && solver_seconds<o.solver_time_s) {
            ceres::Solver::Options config;config.max_num_iterations=o.iterations;
            config.max_solver_time_in_seconds=std::max(1e-6,o.solver_time_s-solver_seconds);
            config.function_tolerance=o.function_tolerance;config.gradient_tolerance=o.gradient_tolerance;
            config.parameter_tolerance=o.parameter_tolerance;
            config.linear_solver_type=ceres::SPARSE_SCHUR;config.trust_region_strategy_type=ceres::DOGLEG;
            config.num_threads=1;config.minimizer_progress_to_stdout=false;
            ceres::Solver::Summary summary;const auto solve_begin=Clock::now();ceres::Solve(config,&problem,&summary);
            solver_seconds+=milliseconds(solve_begin)/1000.;r.solver_iterations+=summary.iterations.size();r.solver_message=summary.message;
            ++r.joint_passes;r.solver_termination=int(summary.termination_type);r.native_converged=summary.termination_type==ceres::CONVERGENCE;
            r.refinement_solved=summary.IsSolutionUsable();
            if(!r.refinement_solved)return fail(r,"unusable_thirdparty_solution");
            double acc_step=0.,gyr_step=0.;
            for(size_t k=0;k<pre.size();++k) {
                acc_step=std::max(acc_step,(r.states[k].ba()-pre[k]->linearized_ba).norm());
                gyr_step=std::max(gyr_step,(r.states[k].bg()-pre[k]->linearized_bg).norm());
            }
            r.acc_step=std::max(r.acc_step,acc_step);r.joint_gyr_step=std::max(r.joint_gyr_step,gyr_step);
            if(acc_step<=o.max_acc_bias_step && gyr_step<=o.max_gyr_bias_step)pass=passes-2;
            continue;
        }
        double visual_sum=0.,imu_sum=0.;
        for(size_t k=0;k<pairs.size();++k) {
            const auto &pair=pairs[k];const auto &a=r.states[pair.i],&b=r.states[pair.j];double residual;
            if((a.position()+a.rotation()*in.camera_translation-b.position()-b.rotation()*in.camera_translation).norm()<o.min_baseline_m)
                return fail(r,"collapsed_visual_baseline");
            if(!visual_factors[k](a.p.data(),a.q.data(),b.p.data(),b.q.data(),&residual))return fail(r,"invalid_visual_residual");
            visual_sum+=residual*residual;
        }
        for(size_t k=0;k<pre.size();++k) {
            const auto &a=r.states[k],&b=r.states[k+1];Eigen::Matrix<double,15,1> residual;
            imu_factors[k](a.p.data(),a.q.data(),a.sb.data(),b.p.data(),b.q.data(),b.sb.data(),residual.data());imu_sum+=residual.squaredNorm();
        }
        r.visual_rms=std::sqrt(visual_sum/pairs.size());r.imu_rms=std::sqrt(imu_sum/(15.*pre.size()));
        if(!std::isfinite(r.visual_rms) || !std::isfinite(r.imu_rms) || r.visual_rms>o.max_visual_rms || r.imu_rms>o.max_imu_rms)
            return fail(r,"residual_quality_failed");
        ceres::Problem::EvaluateOptions evaluation;evaluation.apply_loss_function=false;problem.GetParameterBlocks(&evaluation.parameter_blocks);
        evaluation.parameter_blocks.erase(std::remove_if(evaluation.parameter_blocks.begin(),evaluation.parameter_blocks.end(),
            [&](double *b){return problem.IsParameterBlockConstant(b);}),evaluation.parameter_blocks.end());
        evaluation.residual_blocks=blocks;ceres::CRSMatrix jacobian;double cost;
        if(!problem.Evaluate(evaluation,&cost,nullptr,nullptr,&jacobian))return fail(r,"data_jacobian_failed");
        Eigen::MatrixXd dense=Eigen::MatrixXd::Zero(jacobian.num_rows,jacobian.num_cols);
        for(int row=0;row<jacobian.num_rows;++row)for(int k=jacobian.rows[row];k<jacobian.rows[row+1];++k)dense(row,jacobian.cols[k])=jacobian.values[k];
        r.data_condition=columnCondition(dense);
        if(r.data_condition<o.min_condition_ratio)return fail(r,"weak_joint_observability");
        break;
    }
    return true;
}
} // namespace structureless
