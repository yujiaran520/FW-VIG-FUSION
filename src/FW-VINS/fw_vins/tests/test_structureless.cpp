#include "../src/initial/structureless_initialization.h"
#include "../src/initial/thirdparty_viba_factors.h"
#include "../src/initial/structureless_internal.h"
#include "../src/estimator/estimator.h"
#include "thirdparty_reference_bridge.h"
#include <iostream>
#include <random>
#include <limits>
#include <fstream>
#include <sstream>
#include <unistd.h>
#include <cstdlib>

using namespace structureless;
void check(bool value,const char *message) {if(!value)throw std::runtime_error(message);}

void checkSameOptions(const Options &actual,const Options &expected) {
#define SAME(field) check(actual.field==expected.field,"configuration changed " #field)
    SAME(enabled);SAME(refine);SAME(diagnostics);SAME(reject_clipped_imu);SAME(drt_mode);
    SAME(min_tracks);SAME(min_pair_tracks);SAME(iterations);SAME(relinearizations);
    SAME(min_span_s);SAME(max_span_s);SAME(min_parallax_px);SAME(min_baseline_m);SAME(pixel_sigma);
    SAME(solver_time_s);SAME(huber_sigma);SAME(function_tolerance);SAME(gradient_tolerance);SAME(parameter_tolerance);
    SAME(min_condition_ratio);SAME(max_visual_rms);SAME(max_imu_rms);SAME(min_depth_fraction);
    SAME(max_speed_mps);SAME(max_acc_bias);SAME(max_gyr_bias);SAME(max_acc_bias_step);SAME(max_gyr_bias_step);
#undef SAME
}

// Independent pre-simplification YAML values, not generated from Options.
const std::string legacyDefaultConfiguration=R"(%YAML:1.0
structureless_initialization: 0
structureless_init_drt_mode: 0
structureless_init_refine: 1
structureless_init_diagnostics: 1
structureless_init_reject_clipped_imu: 1
structureless_init_min_tracks: 30
structureless_init_min_pair_tracks: 15
structureless_init_min_span_s: 0.5
structureless_init_max_span_s: 5.0
structureless_init_min_parallax_px: 1.5
structureless_init_min_baseline_m: 0.005
structureless_init_pixel_sigma: 1.5
structureless_init_solver_time_s: 0.5
structureless_init_iterations: 1000
structureless_init_relinearizations: 3
structureless_init_huber_sigma: 1.0
structureless_init_function_tolerance: 1.0e-20
structureless_init_gradient_tolerance: 1.0e-20
structureless_init_parameter_tolerance: 1.0e-20
structureless_init_min_condition_ratio: 1.0e-6
structureless_init_max_visual_rms: 3.0
structureless_init_max_imu_rms: 5.0
structureless_init_min_depth_fraction: 0.6
structureless_init_max_speed_mps: 30.0
structureless_init_max_acc_bias: 2.5
structureless_init_max_gyr_bias: 1.0
structureless_init_max_acc_bias_step: 0.2
structureless_init_max_gyr_bias_step: 0.02
)";

struct Fixture {
    Input input;
    std::vector<std::unique_ptr<IntegrationBase>> storage;
    std::vector<State> truth;
    Fixture(bool moving=true,Eigen::Vector3d ba=Eigen::Vector3d::Zero(),Eigen::Vector3d bg=Eigen::Vector3d::Zero(),double step=.2) {
        input.camera_rotation=Eigen::AngleAxisd(.12,Eigen::Vector3d(.3,-.6,.4).normalized()).toRotationMatrix();
        input.camera_translation=Eigen::Vector3d(.04,-.01,.02);
        input.focal_length=390.;input.gravity_norm=G.norm();
        auto imu=[&](double t) {
            Eigen::Matrix<double,6,1> measurement;
            if(moving)measurement<<.5+1.5*std::sin(4*t),.2+1.1*std::cos(3*t),G.z()+.8*std::sin(6*t),
                .6*std::sin(3*t),.5*std::cos(5*t),.5*std::sin(7*t);
            else measurement<<0.,0.,G.z(),0.,0.,0.;
            measurement.head<3>()+=ba;measurement.tail<3>()+=bg;return measurement;
        };
        State state;
        if(moving)Eigen::Map<Eigen::Vector3d>(state.sb.data())=Eigen::Vector3d(1.,.1,-.05);
        for(int frame=0;frame<11;++frame) {
            input.times.push_back(frame*step);truth.push_back(state);
            if(frame==10)break;
            auto initial=imu(frame*step);
            std::unique_ptr<IntegrationBase> pre(new IntegrationBase(initial.head<3>(),initial.tail<3>(),Eigen::Vector3d::Zero(),Eigen::Vector3d::Zero()));
            IntegrationBase exact(initial.head<3>(),initial.tail<3>(),ba,bg);
            for(int sample=1;sample<=static_cast<int>(std::round(step/.005));++sample) {
                const auto measurement=imu(frame*step+sample*.005);
                pre->push_back(.005,measurement.head<3>(),measurement.tail<3>());
                exact.push_back(.005,measurement.head<3>(),measurement.tail<3>());
            }
            input.intervals.push_back(pre.get());storage.push_back(std::move(pre));
            const Eigen::Vector3d p=state.position()+state.velocity()*step-.5*G*step*step+state.rotation()*exact.delta_p;
            const Eigen::Vector3d v=state.velocity()-G*step+state.rotation()*exact.delta_v;
            const Eigen::Quaterniond q=(state.rotation()*exact.delta_q).normalized();
            Eigen::Map<Eigen::Vector3d>(state.p.data())=p;
            Eigen::Map<Eigen::Vector3d>(state.sb.data())=v;
            Eigen::Map<Eigen::Quaterniond>(state.q.data())=q;
            Eigen::Map<Eigen::Vector3d>(state.sb.data()+3)=ba;
            Eigen::Map<Eigen::Vector3d>(state.sb.data()+6)=bg;
        }
        std::mt19937 random(7);std::uniform_real_distribution<double> xy(-2.,2.),z(4.,9.);
        for(int feature=0;feature<80;++feature) {
            const Eigen::Vector3d point(xy(random),xy(random),z(random));Track track;track.id=feature;
            for(int frame=0;frame<11;++frame) {
                const auto &s=truth[frame];
                const Eigen::Vector3d local=input.camera_rotation.transpose()*(s.rotation().conjugate()*(point-s.position())-input.camera_translation);
                check(local.z()>0.,"fixture point behind camera");
                track.observations.push_back({frame,local/local.z()});
            }
            input.tracks.push_back(track);
        }
    }
};

void testJacobians() {
    Fixture f;
    auto a=f.truth[1],b=f.truth[7];
    ThirdpartyEpipolarFactor factor{f.input.tracks[0].observations[1].point,f.input.tracks[0].observations[7].point,
                         f.input.camera_translation,Eigen::Quaterniond(f.input.camera_rotation),2.};
    ceres::AutoDiffCostFunction<ThirdpartyEpipolarFactor,1,3,4,3,4> cost(new ThirdpartyEpipolarFactor(factor));
    double const *parameters[]={a.p.data(),a.q.data(),b.p.data(),b.q.data()};
    double residual,ja[3],jq[4],jb[3],jr[4];double *jac[]={ja,jq,jb,jr};
    check(cost.Evaluate(parameters,&residual,jac),"epipolar Evaluate failed");
    check(std::abs(residual)<1e-12,"true epipolar residual nonzero");
    const double epsilon=1e-6;
    for(int block=0;block<4;++block) {
        double *values=block==0?a.p.data():block==1?a.q.data():block==2?b.p.data():b.q.data();
        for(int axis=0;axis<3;++axis) {
            const bool quaternion=block%2;
            double saved[4];std::copy(values,values+(quaternion?4:3),saved);
            double plus,minus,expected;
            if(quaternion) {
                ceres::EigenQuaternionParameterization manifold;
                Eigen::Matrix<double,4,3,Eigen::RowMajor> local;
                manifold.ComputeJacobian(saved,local.data());
                expected=Eigen::Map<Eigen::RowVector4d>(jac[block]).dot(local.col(axis));
                double delta[3]={0.,0.,0.};delta[axis]=epsilon;manifold.Plus(saved,delta,values);
                check(cost.Evaluate(parameters,&plus,nullptr),"quaternion plus failed");
                delta[axis]=-epsilon;manifold.Plus(saved,delta,values);
                check(cost.Evaluate(parameters,&minus,nullptr),"quaternion minus failed");
            } else {
                expected=jac[block][axis];values[axis]=saved[axis]+epsilon;cost.Evaluate(parameters,&plus,nullptr);
                values[axis]=saved[axis]-epsilon;cost.Evaluate(parameters,&minus,nullptr);
            }
            std::copy(saved,saved+(quaternion?4:3),values);
            check(std::abs((plus-minus)/(2*epsilon)-expected)<1e-7,"epipolar manifold Jacobian mismatch");
        }
    }
    auto &pre=*f.storage[0];ThirdpartyImuFactor imu(pre,G.norm());
    const int index[15]={3,4,5,6,7,8,0,1,2,12,13,14,9,10,11};M15 covariance;
    for(int i=0;i<15;++i)for(int j=0;j<15;++j)covariance(i,j)=pre.covariance(index[i],index[j]);
    check((imu.whitening*covariance*imu.whitening.transpose()-M15::Identity()).norm()<1e-8,"incorrect permuted covariance whitening");
    const auto &s0=f.truth[0],&s1=f.truth[1];Eigen::Matrix<double,15,1> value;
    imu(s0.p.data(),s0.q.data(),s0.sb.data(),s1.p.data(),s1.q.data(),s1.sb.data(),value.data());
    check(value.norm()<1e-7,"true inertial residual nonzero");
    const Eigen::Matrix<double,15,1> vins=pre.evaluate(s0.position(),s0.rotation(),s0.velocity(),s0.ba(),s0.bg(),
                                                    s1.position(),s1.rotation(),s1.velocity(),s1.ba(),s1.bg());
    Eigen::Matrix<double,15,1> reordered;for(int k=0;k<15;++k)reordered[k]=vins[index[k]];
    const Eigen::Matrix<double,15,1> expected=imu.whitening*reordered;
    check((value-expected).norm()<1e-7,"inertial sign convention differs from VINS");
    auto first=s0,second=s1;
    // Nonzero residuals, nonzero bias corrections and arbitrary orientations:
    // checking only the true trajectory can hide wrong rotational derivatives.
    first.sb[3]=.03;first.sb[7]=-.02;second.p[1]+=.04;
    Eigen::Map<Eigen::Quaterniond>(second.q.data())=Eigen::Quaterniond(Eigen::AngleAxisd(.3,Eigen::Vector3d(.2,.5,.7).normalized()))*second.rotation();
    ceres::AutoDiffCostFunction<ThirdpartyImuFactor,15,3,4,9,3,4,9> inertial_cost(new ThirdpartyImuFactor(pre,G.norm()));
    double *blocks[]={first.p.data(),first.q.data(),first.sb.data(),second.p.data(),second.q.data(),second.sb.data()};
    double const *constant_blocks[]={blocks[0],blocks[1],blocks[2],blocks[3],blocks[4],blocks[5]};
    const int dimensions[]={3,4,9,3,4,9};
    using Jacobian=Eigen::Matrix<double,15,Eigen::Dynamic,Eigen::RowMajor>;
    std::vector<Jacobian> derivatives;
    derivatives.reserve(6);
    double *outputs[6];
    for(int k=0;k<6;++k){derivatives.emplace_back(15,dimensions[k]);outputs[k]=derivatives.back().data();}
    check(inertial_cost.Evaluate(constant_blocks,value.data(),outputs),"IMU autodiff Evaluate failed");
    for(int block=0;block<6;++block) {
        const bool quaternion=block==1 || block==4;
        const int tangent=quaternion?3:dimensions[block];
        for(int axis=0;axis<tangent;++axis) {
            double saved[9];std::copy(blocks[block],blocks[block]+dimensions[block],saved);
            Eigen::Matrix<double,15,1> plus,minus,expected_column;
            if(quaternion) {
                ceres::EigenQuaternionParameterization manifold;
                Eigen::Matrix<double,4,3,Eigen::RowMajor> local;manifold.ComputeJacobian(saved,local.data());
                expected_column=derivatives[block]*local.col(axis);
                double delta[3]={0.,0.,0.};delta[axis]=epsilon;manifold.Plus(saved,delta,blocks[block]);
                inertial_cost.Evaluate(constant_blocks,plus.data(),nullptr);
                delta[axis]=-epsilon;manifold.Plus(saved,delta,blocks[block]);
                inertial_cost.Evaluate(constant_blocks,minus.data(),nullptr);
            } else {
                expected_column=derivatives[block].col(axis);
                blocks[block][axis]=saved[axis]+epsilon;inertial_cost.Evaluate(constant_blocks,plus.data(),nullptr);
                blocks[block][axis]=saved[axis]-epsilon;inertial_cost.Evaluate(constant_blocks,minus.data(),nullptr);
            }
            std::copy(saved,saved+dimensions[block],blocks[block]);
            check(((plus-minus)/(2*epsilon)-expected_column).norm()/std::max(1.,expected_column.norm())<1e-6,
                   "third-party IMU manifold/bias Jacobian mismatch");
        }
    }
    factor.lever.setZero();double zero[3]={0.,0.,0.};
    check(!factor(zero,s0.q.data(),zero,s0.q.data(),&residual),"zero baseline accepted");
    const auto rotation=a.rotation().toRotationMatrix();const double yaw=std::atan2(rotation(1,0),rotation(0,0));
    ceres::AutoDiffLocalParameterization<FixedYawQuaternionPlus,4,2> tilt(new FixedYawQuaternionPlus{yaw});
    Eigen::Matrix<double,4,2,Eigen::RowMajor> j;tilt.ComputeJacobian(a.q.data(),j.data());
    double unchanged[4],zero_tilt[2]={};
    check(tilt.Plus(a.q.data(),zero_tilt,unchanged) &&
          (Eigen::Map<Eigen::Vector4d>(unchanged)-Eigen::Map<Eigen::Vector4d>(a.q.data())).norm()<1e-12,
          "fixed-yaw Plus(x,0) is not x");
    double increment[2]={.01,-.02},changed[4];check(tilt.Plus(a.q.data(),increment,changed),"valid tilt step rejected");
    const auto changed_rotation=Eigen::Map<Eigen::Quaterniond>(changed).toRotationMatrix();
    check(std::abs(std::atan2(changed_rotation(1,0),changed_rotation(0,0))-yaw)<1e-10 &&
          (changed_rotation-rotation).norm()>1e-3,"yaw gauge fixed physical roll/pitch or changed yaw");
    double large_step[2]={0.,2.e4};check(tilt.Plus(a.q.data(),large_step,changed),"finite projected-gradient step rejected");
    const auto large_rotation=Eigen::Map<Eigen::Quaterniond>(changed).toRotationMatrix();
    check(std::abs(std::atan2(large_rotation(1,0),large_rotation(0,0))-yaw)<1e-9,
          "large chart step changed the fixed yaw");
    for(int axis=0;axis<2;++axis) {
        double delta[2]={},qp[4],qm[4];delta[axis]=epsilon;tilt.Plus(a.q.data(),delta,qp);
        delta[axis]=-epsilon;tilt.Plus(a.q.data(),delta,qm);
        check(((Eigen::Map<Eigen::Vector4d>(qp)-Eigen::Map<Eigen::Vector4d>(qm))/(2*epsilon)-j.col(axis)).norm()<1e-7,
              "first-pose fixed-yaw manifold derivative mismatch");
    }
    // Direct comparison to the frozen upstream Evaluate implementations, not a
    // hand-copied reference formula. Covariance/model differences are explicit.
    ThirdpartyReferenceInput reference;
    auto fill_pose=[](const State &s,std::array<double,6> &pose) {
        const Eigen::AngleAxisd angle(s.rotation());
        for(int k=0;k<3;++k){pose[k]=angle.angle()*angle.axis()[k];pose[k+3]=s.p[k];}
    };
    fill_pose(first,reference.pose_i);fill_pose(second,reference.pose_j);
    reference.speed_i=first.sb;reference.speed_j=second.sb;
    reference.ray_i=f.input.tracks[0].observations[0].point;reference.ray_j=f.input.tracks[0].observations[1].point;
    reference.lever=f.input.camera_translation;reference.extrinsic=f.input.camera_rotation;
    reference.dp=pre.delta_p;reference.dv=pre.delta_v;reference.delta_rotation=pre.delta_q.toRotationMatrix();
    reference.ba=pre.linearized_ba;reference.bg=pre.linearized_bg;reference.dt=pre.sum_dt;
    reference.jrbg=imu.jqbg;reference.jvba=imu.jvba;reference.jvbg=imu.jvbg;reference.jpba=imu.jpba;reference.jpbg=imu.jpbg;
    reference.covariance=covariance;
    const auto upstream=thirdpartyReference(reference);
    ThirdpartyEpipolarFactor check_visual{reference.ray_i,reference.ray_j,reference.lever,Eigen::Quaterniond(reference.extrinsic),458.654/1.5};
    check_visual(first.p.data(),first.q.data(),second.p.data(),second.q.data(),&residual);
    check(std::abs(residual-upstream.visual)<1e-10,"ported visual residual differs from upstream Evaluate");
    imu(first.p.data(),first.q.data(),first.sb.data(),second.p.data(),second.q.data(),second.sb.data(),value.data());
    const Eigen::Matrix<double,15,1> raw=imu.whitening.triangularView<Eigen::Lower>().solve(value);
    // Upstream rounds interval dt to float in Evaluate; production uses double.
    check((raw-upstream.imu_unwhitened).norm()<1e-6,"ported Log IMU residual differs from upstream Evaluate");
    check(std::abs(value.squaredNorm()-raw.dot(covariance.ldlt().solve(raw)))/std::max(1.,value.squaredNorm())<1e-10,
          "ported full-covariance Mahalanobis cost is incorrect");
    // Native get_information() discards motion/bias covariance cross terms and
    // off-diagonal bias terms. Compare costs only with the SAME covariance model;
    // production deliberately retains all VINS cross terms checked above.
    reference.covariance.setZero();reference.covariance.block<9,9>(0,0)=covariance.block<9,9>(0,0);
    for(int k=9;k<15;++k)reference.covariance(k,k)=covariance(k,k);
    IntegrationBase matched_pre=pre;
    for(int i=0;i<15;++i)for(int j=0;j<15;++j)matched_pre.covariance(index[i],index[j])=reference.covariance(i,j);
    const auto matched_upstream=thirdpartyReference(reference);
    ThirdpartyImuFactor matched_factor(matched_pre,G.norm());
    matched_factor(first.p.data(),first.q.data(),first.sb.data(),second.p.data(),second.q.data(),second.sb.data(),value.data());
    check(std::abs(value.squaredNorm()-matched_upstream.imu_squared_norm)/std::max(1.,value.squaredNorm())<1e-5,
          "same-model IMU Mahalanobis cost differs from upstream Evaluate");
}

void testFourModes() {
    Fixture f;const auto original=f.storage.front()->covariance;
    for(int mode:{0,1})for(bool refine:{false,true}) {
        Options o;o.drt_mode=mode;o.refine=refine;o.solver_time_s=5.;o.iterations=80;
        const auto r=initialize(f.input,o);
        std::cout<<"MODE "<<mode<<'/'<<refine<<' '<<r.stage<<'/'<<r.reason<<" condition="<<r.data_condition<<'\n';
        check(r.success && r.seed_solved && r.states.size()==11,"four-mode dynamic fixture failed");
        check(r.refinement_solved==refine && (r.joint_passes>0)==refine,"refine=0 invoked a joint solve or refine=1 skipped it");
        check(r.valid_depths>=o.min_tracks,"four-mode handoff lacks depths");
        check((f.storage.front()->covariance-original).norm()==0.,"four-mode source preintegration mutated");
    }
}

void testOptions() {
    Options o;o.validate();
    for(int test=0;test<4;++test) {
        auto invalid=o;
        if(test==0)invalid.max_span_s=.1;
        if(test==1)invalid.pixel_sigma=0.;
        if(test==2)invalid.min_pair_tracks=invalid.min_tracks+1;
        if(test==3)invalid.min_condition_ratio=std::numeric_limits<double>::quiet_NaN();
        bool rejected=false;try {invalid.validate();}catch(const std::exception &){rejected=true;}
        check(rejected,"invalid options accepted");
    }
    cv::FileStorage fs("%YAML:1.0\nstructureless_initialization: 0.5\n",cv::FileStorage::READ|cv::FileStorage::MEMORY);
    bool rejected=false;try {readOptions(fs);}catch(const std::exception &){rejected=true;}
    check(rejected,"fractional boolean accepted");
    cv::FileStorage unknown("%YAML:1.0\nstructureless_init_typo: 1\n",cv::FileStorage::READ|cv::FileStorage::MEMORY);
    rejected=false;try {readOptions(unknown);}catch(const std::exception &){rejected=true;}
    check(rejected,"misspelled option accepted");
    for(const auto *key:{"structureless_init_gyro_time_s","structureless_init_gyro_iterations","structureless_init_max_pairs_per_track"}) {
        cv::FileStorage legacy(std::string("%YAML:1.0\n")+key+": 1\n",cv::FileStorage::READ|cv::FileStorage::MEMORY);
        rejected=false;try {readOptions(legacy);}catch(const std::exception &){rejected=true;}
        check(rejected,"obsolete independent-seed option silently accepted");
    }
    for(int mode:{0,1})for(int refine:{0,1}) {
        cv::FileStorage mode_config("%YAML:1.0\nstructureless_init_drt_mode: "+std::to_string(mode)+"\nstructureless_init_refine: "+std::to_string(refine)+"\n",cv::FileStorage::READ|cv::FileStorage::MEMORY);
        readOptions(mode_config);check(options.drt_mode==mode && options.refine==bool(refine),"four-mode config selection failed");
    }
    Options invalid;invalid.drt_mode=2;rejected=false;
    try{invalid.validate();}catch(const std::exception &){rejected=true;}
    check(rejected,"unknown DRT mode accepted");options=Options();
}

void testMinimalOptions() {
    cv::FileStorage legacy(legacyDefaultConfiguration,cv::FileStorage::READ|cv::FileStorage::MEMORY);
    readOptions(legacy);const Options previous=options;
    checkSameOptions(previous,Options());
    const std::string minimal="%YAML:1.0\nstructureless_initialization: 0\nstructureless_init_drt_mode: 0\n"
        "structureless_init_refine: 1\nstructureless_init_diagnostics: 1\nstructureless_init_solver_time_s: 0.5\n";
    cv::FileStorage compact(minimal,cv::FileStorage::READ|cv::FileStorage::MEMORY);
    readOptions(compact);checkSameOptions(options,previous);
    for(int mode:{0,1})for(int refine:{0,1}) {
        const std::string selected="%YAML:1.0\nstructureless_initialization: 1\nstructureless_init_drt_mode: "+
            std::to_string(mode)+"\nstructureless_init_refine: "+std::to_string(refine)+"\n";
        cv::FileStorage config(selected,cv::FileStorage::READ|cv::FileStorage::MEMORY);
        readOptions(config);auto expected=previous;expected.enabled=true;expected.drt_mode=mode;expected.refine=refine;
        checkSameOptions(options,expected);
    }
    cv::FileStorage advanced("%YAML:1.0\nstructureless_init_reject_clipped_imu: 0\nstructureless_init_iterations: 80\n"
        "structureless_init_min_tracks: 40\n",cv::FileStorage::READ|cv::FileStorage::MEMORY);
    readOptions(advanced);auto expected=previous;expected.reject_clipped_imu=false;expected.iterations=80;expected.min_tracks=40;
    checkSameOptions(options,expected);
    // A second load must restore every omitted field, not inherit advanced state.
    readOptions(compact);checkSameOptions(options,previous);
    cv::FileStorage empty("%YAML:1.0\nunrelated: 1\n",cv::FileStorage::READ|cv::FileStorage::MEMORY);
    readOptions(empty);checkSameOptions(options,previous);
    std::cout<<"PASS minimal/full 28-field options equivalence, legacy overrides and reset\n";
}

void testConfigurationReader(const std::string &directory) {
    cv::FileStorage legacy(legacyDefaultConfiguration,cv::FileStorage::READ|cv::FileStorage::MEMORY);
    readOptions(legacy);const Options previous=options;
    char pattern[]="/tmp/opencode/structureless-config-test-XXXXXX";
    const char *temporary=mkdtemp(pattern);check(temporary!=nullptr,"cannot create config test directory");
    const std::string root=temporary;
    auto text=[&](const std::string &name) {
        std::ifstream stream(directory+"/"+name);check(stream.good(),"main config absent");
        std::ostringstream buffer;buffer<<stream.rdbuf();std::string config=buffer.str();
        const size_t start=config.find("output_path:");check(start!=std::string::npos,"output field absent");
        config.replace(start,config.find('\n',start)-start,"output_path: \""+root+"\"");return config;
    };
    auto read=[&](const std::string &config) {
        const std::string path=root+"/config.yaml";
        {std::ofstream stream(path);stream<<config;}
        RIC.clear();TIC.clear();CAM_NAMES.clear();readParameters(path);
    };
    for(const auto &name:{"d435i_imu_mono.yaml","d435i_imu_stereo.yaml","cuav_imu_forward_mono.yaml",
                          "cuav_imu_forward_stereo.yaml","cuav_imu_45deg_mono.yaml","cuav_imu_45deg_stereo.yaml",
                          "../euroc/euroc_mono_imu_config.yaml"}) {
        read(text(name));check(!options.enabled && options.refine,"main config did not preserve disabled default");
        checkSameOptions(options,previous);
    }
    auto config=text("d435i_imu_mono.yaml");
    const auto switch_position=config.find("structureless_initialization: 0");
    config.replace(switch_position,std::string("structureless_initialization: 0").size(),"structureless_initialization: 1");
    read(config);check(options.enabled && USE_IMU && !STEREO,"mono IMU enable failed");
    for(const auto &replacement:{std::make_pair(std::string("num_of_cam: 1"),std::string("num_of_cam: 2")),
                                std::make_pair(std::string("imu: 1"),std::string("imu: 0"))}) {
        auto invalid=config;invalid.replace(invalid.find(replacement.first),replacement.first.size(),replacement.second);
        bool rejected=false;try {read(invalid);}catch(const std::exception &error) {
            rejected=std::string(error.what()).find("requires imu: 1 and num_of_cam: 1")!=std::string::npos;
        }
        check(rejected,"incompatible sensor configuration accepted");
    }
    unlink((root+"/config.yaml").c_str());unlink((root+"/vio.csv").c_str());rmdir(root.c_str());
}

void testInitialization() {
    Fixture f(true,Eigen::Vector3d(.015,-.01,.008),Eigen::Vector3d(.002,-.001,.0015));
    Options o;o.solver_time_s=5.;o.iterations=80;o.relinearizations=3;
    const auto original_cov=f.storage[0]->covariance;
    auto seed_options=o;seed_options.refine=false;
    const auto seed_result=initialize(f.input,seed_options);
    std::cout<<"DRT-only: "<<seed_result.stage<<'/'<<seed_result.reason<<" condition="<<seed_result.data_condition<<'\n';
    check(seed_result.success,"DRT-only valid fixture rejected");
    const auto result=initialize(f.input,o);
    std::cout<<"Joint: "<<result.stage<<'/'<<result.reason<<" condition="<<result.data_condition
             <<" visual="<<result.visual_rms<<" imu="<<result.imu_rms<<" total_ms="<<result.total_ms<<'\n';
    check(result.success,"joint valid fixture rejected");
    // Upstream fixes the first camera center, not the first IMU position.
    check(((result.states.back().position()-result.states.front().position())-
           (f.truth.back().position()-f.truth.front().position())).norm()<.01,"joint metric displacement inaccurate");
    check((result.states.back().velocity()-f.truth.back().velocity()).norm()<.02,"joint velocity inaccurate");
    check((result.gravity-G).norm()<.02,"joint gravity inaccurate");
    check((f.storage[0]->covariance-original_cov).norm()==0. && f.storage[0]->linearized_bg.norm()==0.,"source IMU mutated");
    check(result.valid_depths>=o.min_tracks,"accepted without handoff structure");
    auto bad=f.input;bad.tracks.clear();check(!initialize(bad,o).success,"empty features accepted");
    bad=f.input;bad.times[4]=bad.times[3];check(!initialize(bad,o).success,"reversed timestamps accepted");
    bad=f.input;bad.tracks[0].observations[0].point.x()=std::numeric_limits<double>::quiet_NaN();
    check(!initialize(bad,o).success,"nonfinite observation accepted");
    bad=f.input;bad.clipping_limits[2]=1.;
    const auto clipped=initialize(bad,o);check(!clipped.success && clipped.reason=="suspect_or_invalid_imu_sample","configured clipping not rejected");
    Fixture stationary(false);const auto rejected=initialize(stationary.input,o);
    std::cout<<"Stationary rejected: "<<rejected.stage<<'/'<<rejected.reason<<'\n';
    check(!rejected.success,"stationary no-parallax fixture accepted");
    Fixture rotation_only;
    rotation_only.input.camera_translation.setZero();
    for(auto &track:rotation_only.input.tracks) {
        const Eigen::Vector3d point=rotation_only.input.camera_rotation*track.observations.front().point*5.;
        for(auto &ob:track.observations) {
            const Eigen::Vector3d local=rotation_only.input.camera_rotation.transpose()*
                (rotation_only.truth[ob.frame].rotation().conjugate()*point);
            ob.point=local/local.z();
        }
    }
    const auto pure_rotation=initialize(rotation_only.input,o);
    check(!pure_rotation.success,"pure-rotation visual geometry accepted");
    auto missing_last_frame=f.input;
    for(auto &track:missing_last_frame.tracks)track.observations.pop_back();
    // Broken frame coverage must not pass on a low mean cost alone.
    check(!initialize(missing_last_frame,o).success,"missing newest-frame connectivity accepted");
    Fixture weak(true,Eigen::Vector3d(.015,-.01,.008),Eigen::Vector3d(.002,-.001,.0015),.1);
    const auto weak_result=initialize(weak.input,seed_options);
    std::cout<<"Short window: "<<weak_result.stage<<'/'<<weak_result.reason<<" condition="<<weak_result.data_condition<<'\n';
    // The old top-K/free-gravity graph rejected this fixture at 1e-6. Its
    // numerical condition is not a contract of the replacement fixed-gravity,
    // all-pair graph. Test the unchanged rejection mechanism explicitly instead
    // of demanding the old graph's classification or loosening a production gate.
    auto strict_condition=seed_options;strict_condition.min_condition_ratio=.99;
    const auto condition_rejected=initialize(weak.input,strict_condition);
    check(!condition_rejected.success && condition_rejected.reason=="weak_joint_observability",
          "configured conditioning gate not explicitly enforced");
}

void testEstimatorHandoff(int drt_mode,bool refine) {
    Fixture fixture;
    FwVinsEstimator estimator;
    USE_IMU=1;NUM_OF_CAM=1;STEREO=0;ESTIMATE_EXTRINSIC=0;ESTIMATE_TD=0;
    DIAGNOSTICS=0;MECHANISM_DIAGNOSTICS=0;FOCAL_LENGTH=fixture.input.focal_length;
    flapping::options.enabled=false;
    estimator.ric[0]=fixture.input.camera_rotation;estimator.tic[0]=fixture.input.camera_translation;
    estimator.td=0.;estimator.frame_count=10;estimator.marginalization_flag=FwVinsEstimator::MARGIN_OLD;
    for(int frame=0;frame<11;++frame) {
        estimator.Headers[frame]=fixture.input.times[frame];
        estimator.Ps[frame]=Eigen::Vector3d(42.,-7.,3.);estimator.Vs[frame]=Eigen::Vector3d(4.,5.,6.);
        std::map<int,std::vector<std::pair<int,Eigen::Matrix<double,7,1>>>> observations;
        for(const auto &track:fixture.input.tracks) {
            Eigen::Matrix<double,7,1> measurement=Eigen::Matrix<double,7,1>::Zero();
            measurement.head<3>()=track.observations[frame].point;
            observations[track.id].push_back({0,measurement});
        }
        estimator.f_manager.addFeatureCheckParallax(frame,observations,0.);
        if(frame)estimator.pre_integrations[frame]=new IntegrationBase(*fixture.storage[frame-1]);
    }
    Options controls;controls.enabled=true;controls.static_fallback=true;controls.diagnostics=false;controls.solver_time_s=5.;
    controls.drt_mode=drt_mode;controls.refine=refine;
    auto reject=controls;reject.min_tracks=100;options=reject;
    const Eigen::Vector3d before_g=estimator.g;
    const auto before_covariance=estimator.pre_integrations[1]->covariance;
    check(!estimator.initializeMonocularInertial(),"insufficient wrapper input accepted");
    check(estimator.f_manager.feature.size()==80 && (estimator.g-before_g).norm()==0. &&
          (estimator.Ps[0]-Eigen::Vector3d(42.,-7.,3.)).norm()==0. &&
          (estimator.Vs[10]-Eigen::Vector3d(4.,5.,6.)).norm()==0. &&
          (estimator.pre_integrations[1]->covariance-before_covariance).norm()==0.,"rejected wrapper mutated live state");
    options=controls;
    check(estimator.initializeMonocularInertial(),"estimator handoff rejected valid input");
    check(estimator.initializationReason=="accepted","static fallback displaced a successful dynamic result");
    check(estimator.Ps[0].norm()<1e-9 && (estimator.g-G).norm()<1e-8,"handoff frame/gravity alignment failed");
    check(estimator.f_manager.getFeatureCount()>=controls.min_tracks,"handoff lost backend features");
    check((estimator.pre_integrations[1]->linearized_ba-estimator.Bas[0]).norm()<1e-12,"handoff bias repropagation missing");
    SOLVER_TIME=.04;NUM_ITERATIONS=8;
    char diagnostic_template[]="/tmp/opencode/initialization-diagnostics-XXXXXX";
    char *diagnostic_dir=mkdtemp(diagnostic_template);check(diagnostic_dir,"cannot create diagnostic fixture directory");
    const std::string old_output=OUTPUT_FOLDER;OUTPUT_FOLDER=diagnostic_dir;
    const auto before_position=estimator.Ps[10];const auto before_imu=estimator.pre_integrations[1]->covariance;
    const auto before_tracks=estimator.f_manager.feature.size();
    const int old_diagnostics=DIAGNOSTICS;DIAGNOSTICS=1;
    estimator.initializationAttempt=1;estimator.initializationReason="accepted";
    estimator.writeInitializationEvent("initializer",true,1.25);
    check((estimator.Ps[10]-before_position).norm()==0. && (estimator.pre_integrations[1]->covariance-before_imu).norm()==0. &&
          estimator.f_manager.feature.size()==before_tracks,"common diagnostic observer mutated estimator");
    std::ifstream event_file(OUTPUT_FOLDER+"/initialization_events.csv");std::string event_header,event_line;
    std::getline(event_file,event_header);std::getline(event_file,event_line);
    check(event_header.find("finite_states")!=std::string::npos && event_line.find("initializer")!=std::string::npos,
          "common diagnostics missing accepted event");
    estimator.initializationEvents.close();
    unlink((OUTPUT_FOLDER+"/initialization_events.csv").c_str());
    rmdir(OUTPUT_FOLDER.c_str());OUTPUT_FOLDER=old_output;DIAGNOSTICS=old_diagnostics;
    ProjectionTwoFrameOneCamFactor::sqrt_info=FOCAL_LENGTH/1.5*Eigen::Matrix2d::Identity();
    estimator.optimization(); // original structured backend, no ROS publishers or bag needed
    for(int frame=0;frame<11;++frame)check(estimator.Ps[frame].allFinite() && estimator.Vs[frame].allFinite(),
                                         "original backend failed after handoff");
    estimator.clearState();options=Options();
}

void testBiasRelinearization() {
    const Eigen::Vector3d bg(.075,-.035,.015),ba(.24,-.12,.08);
    Fixture fixture(true,ba,bg);
    Options controls;controls.solver_time_s=5.;
    controls.iterations=80;controls.relinearizations=3;
    const auto covariance=fixture.storage.front()->covariance;
    const auto result=initialize(fixture.input,controls);
    std::cout<<"High bias: "<<result.stage<<'/'<<result.reason<<" gyro="<<result.gyro_bias.transpose()
             <<" gyro passes="<<result.gyro_passes<<" step="<<result.gyro_step<<'\n';
    check(result.success,"physically valid high bias rejected instead of reintegrated");
    check(result.gyro_step>controls.max_gyr_bias_step && result.gyro_passes==1,"original single gyro solve was not used");
    check(std::abs(result.gravity.norm()-fixture.input.gravity_norm)<1e-10 && result.seed_gravity_input_norm>0.,"original gravity projection not recorded");
    check((result.states.back().bg()-bg).norm()<.01,"relinearized gyro bias inaccurate");
    check(((result.states.back().position()-result.states.front().position())-
           (fixture.truth.back().position()-fixture.truth.front().position())).norm()<.03,"high bias metric displacement inaccurate");
    check((fixture.storage.front()->covariance-covariance).norm()==0. && fixture.storage.front()->linearized_bg.norm()==0.,
          "relinearization modified source measurements");
    // Lower physical bias bounds must still reject; relinearization is not an
    // excuse to disable safety, geometry, residual, or rank acceptance gates.
    controls.max_gyr_bias=.01;
    const auto invalid=initialize(fixture.input,controls);
    check(!invalid.success && invalid.reason=="state_physical_gate_failed","physical gyro bias gate bypassed");
}

void testIndependentCandidateAvailability() {
    Fixture fixture(true,Eigen::Vector3d(.15,-.08,.06),Eigen::Vector3d(.075,-.035,.015));
    Options controls;controls.solver_time_s=5.;controls.iterations=80;controls.relinearizations=3;
    controls.max_imu_rms=1e-12;controls.refine=false;
    const auto seed=initialize(fixture.input,controls);
    check(!seed.success && seed.seed_solved && !seed.refinement_solved && seed.states.size()==11,
          "engineering rejection erased a complete unrefined seed");
    controls.refine=true;
    const auto joint=initialize(fixture.input,controls);
    check(!joint.success && joint.seed_solved && joint.refinement_solved && joint.states.size()==11,
          "engineering rejection erased a complete refined candidate");
    auto invalid=fixture.input;invalid.tracks.clear();
    const auto absent=initialize(invalid,controls);
    check(!absent.seed_solved && !absent.refinement_solved,"incomplete seed misclassified as a scorable candidate");
}

int main(int argc,char **argv) {
    try {
        if(argc>1)testConfigurationReader(argv[1]);
        ACC_N.setConstant(.03);GYR_N.setConstant(.003);ACC_W.setConstant(.001);GYR_W.setConstant(.0001);
        IMU_NOISE_IS_DENSITY=1;G=Eigen::Vector3d(0.,0.,9.81);
        testJacobians();testOptions();testMinimalOptions();testFourModes();testInitialization();
        for(int mode:{0,1})for(bool refine:{false,true})testEstimatorHandoff(mode,refine);
        testBiasRelinearization();testIndependentCandidateAvailability();
        std::cout<<"PASS structureless initialization numerical/degeneracy tests\n";return 0;
    } catch(const std::exception &error) {std::cerr<<"FAIL "<<error.what()<<'\n';return 1;}
}
