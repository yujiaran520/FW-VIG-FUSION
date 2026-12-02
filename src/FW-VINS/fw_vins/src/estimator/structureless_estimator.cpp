#include "estimator.h"
#include "../initial/structureless_initialization.h"
#include <iomanip>

bool FwVinsEstimator::initialStructureless() {
    structureless::Input input;
    input.camera_rotation=ric[0];input.camera_translation=tic[0];
    input.gravity_norm=G.norm();input.focal_length=FOCAL_LENGTH;
    input.clipping_limits=flapping::options.clipping_limits;
    for(int i=0;i<=frame_count;++i) {
        input.times.push_back(Headers[i]);
        if(i)input.intervals.push_back(pre_integrations[i]);
    }
    for(const auto &feature:f_manager.feature) {
        structureless::Track track;track.id=feature.feature_id;
        for(size_t k=0;k<feature.feature_per_frame.size();++k) {
            const int frame=feature.start_frame+static_cast<int>(k);
            if(frame<=frame_count)track.observations.push_back({frame,feature.feature_per_frame[k].point});
        }
        if(!track.observations.empty())input.tracks.push_back(std::move(track));
    }
    const auto result=structureless::initialize(input,structureless::options);
    initializationReason=result.success?result.stage:result.stage+"/"+result.reason;
    const bool staticAccepted=result.stage=="static_accepted";
    const char *seedBackend=staticAccepted?"static_imu":structureless::seedBackend(structureless::options);
    if(structureless::options.diagnostics) {
        if(!structurelessDiagnostics.is_open()) {
            structurelessDiagnostics.open(OUTPUT_FOLDER+"/initialization_diagnostics.csv");
            if(!structurelessDiagnostics)throw std::runtime_error("cannot open initialization diagnostics");
            structurelessDiagnostics<<"segment,image_time,span_s,refine,accepted,stage,reason,tracks,pairs,valid_depths,"
                "seed_scale,translation_condition,alignment_condition,data_condition,visual_rms_sigma,imu_rms_sigma,"
                "gyro_ms,seed_ms,refinement_ms,total_ms,solver_iterations,newest_speed_mps,newest_ba_norm,newest_bg_norm,solver_message,"
                "gyro_bx,gyro_by,gyro_bz,gyro_passes,joint_passes,max_gyro_step,max_acc_step,max_joint_gyr_step,"
                "seed_backend,seed_gravity_input_norm,seed_gravity_projection_mps2,refinement_backend,drt_mode,native_converged,solver_termination,"
                "rest_reason,rest_ms\n";
            structurelessDiagnostics<<std::setprecision(17);
        }
        auto clean=[](std::string value){for(char &c:value)if(c==',' || c=='\n' || c=='\r')c=' ';return value;};
        const auto *last=result.states.empty()?nullptr:&result.states.back();
        structurelessDiagnostics<<diagnosticsSegment<<','<<Headers[frame_count]<<','<<input.times.back()-input.times.front()<<','
            <<structureless::options.refine<<','<<result.success<<','<<result.stage<<','<<clean(result.reason)<<','
            <<result.tracks<<','<<result.pairs<<','<<result.valid_depths<<','<<result.scale<<','
            <<result.translation_condition<<','<<result.alignment_condition<<','<<result.data_condition<<','
            <<result.visual_rms<<','<<result.imu_rms<<','<<result.gyro_ms<<','<<result.seed_ms<<','<<result.refinement_ms<<','
            <<result.total_ms<<','<<result.solver_iterations<<','<<(last?last->velocity().norm():0.)<<','
            <<(last?last->ba().norm():0.)<<','<<(last?last->bg().norm():0.)<<','<<clean(result.solver_message)<<','
            <<result.gyro_bias.x()<<','<<result.gyro_bias.y()<<','<<result.gyro_bias.z()<<','<<result.gyro_passes<<','
            <<result.joint_passes<<','<<result.gyro_step<<','<<result.acc_step<<','<<result.joint_gyr_step
            <<','<<seedBackend<<','<<result.seed_gravity_input_norm<<','<<result.seed_gravity_projection_mps2
            <<','<<(!staticAccepted && structureless::options.refine?structureless::refinementBackend():"none")<<','<<structureless::options.drt_mode
            <<','<<result.native_converged<<','<<result.solver_termination<<','<<result.rest_reason<<','<<result.rest_ms<<'\n';
        structurelessDiagnostics.flush();
    }
    if(!result.success) {
        ROS_INFO("Structureless initialization rejected: %s/%s",result.stage.c_str(),result.reason.c_str());
        return false; // never silently fall back to SfM or select the better result
    }
    const Eigen::Matrix3d tilt=Utility::g2R(result.gravity);
    const double yaw=Utility::R2ypr(tilt*result.states.front().rotation().toRotationMatrix()).x();
    const Eigen::Matrix3d alignment=Utility::ypr2R(Eigen::Vector3d(-yaw,0.,0.))*tilt;
    g=alignment*result.gravity;
    for(int i=0;i<=frame_count;++i) {
        const auto &state=result.states[i];
        Ps[i]=alignment*(state.position()-result.states.front().position());Rs[i]=alignment*state.rotation().toRotationMatrix();
        Vs[i]=alignment*state.velocity();Bas[i]=state.ba();Bgs[i]=state.bg();
        auto found=all_image_frame.find(Headers[i]);
        if(found!=all_image_frame.end()) {
            found->second.R=Rs[i];found->second.T=Ps[i];found->second.is_key_frame=true;
        }
        if(i && pre_integrations[i])pre_integrations[i]->repropagate(Bas[i-1],Bgs[i-1]);
        Eigen::Map<flapping::V12>(para_Flapping[i]).setZero(); // coefficients were not estimated by this initializer
    }
    if(tmp_pre_integration)tmp_pre_integration->repropagate(Bas[frame_count],Bgs[frame_count]);
    // Only now commit structure. Long tracks rejected by the post-solve depth check
    // must not be inserted into the backend with a fabricated INIT_DEPTH=5m.
    for(auto it=f_manager.feature.begin();it!=f_manager.feature.end();) {
        const auto found=result.depths.find(it->feature_id);
        if(it->feature_per_frame.size()>=4 && found==result.depths.end()) {
            it=f_manager.feature.erase(it);continue;
        }
        it->estimated_depth=found==result.depths.end()?-1.:found->second;
        it->solve_flag=found==result.depths.end()?0:1;++it;
    }
    ROS_INFO("Initialization accepted (%s): tracks=%d pairs=%d depths=%d total=%.3f ms",
             seedBackend,result.tracks,result.pairs,result.valid_depths,result.total_ms);
    return true;
}
