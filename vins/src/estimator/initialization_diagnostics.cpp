#include "estimator.h"
#include <chrono>
#include <iomanip>
#include <sstream>
#include <sys/stat.h>
#include <cerrno>

// Observers only: neither modifies features, IMU buffers, states, or acceptance.
void Estimator::writeInitializationInput(bool capture_window) {
    if(!DIAGNOSTICS)return;
    // Cache the PRE-solve input, not post-handoff filtered features. Only first
    // and first accepted inputs are persisted; buffers are bounded to one window.
    std::ostringstream features,imu;
    features<<"id,frame,image_time,x,y,z\n"<<std::setprecision(17);
    for(const auto &track:f_manager.feature)for(size_t k=0;k<track.feature_per_frame.size();++k) {
        const int frame=track.start_frame+static_cast<int>(k);if(frame>frame_count)continue;
        const auto &p=track.feature_per_frame[k].point;
        features<<track.feature_id<<','<<frame<<','<<Headers[frame]<<','<<p.x()<<','<<p.y()<<','<<p.z()<<'\n';
    }
    imu<<"interval,sample,end_image_time,dt,ax,ay,az,gx,gy,gz\n"<<std::setprecision(17);
    for(int i=1;i<=frame_count;++i)if(pre_integrations[i]) {
        const auto &p=*pre_integrations[i];
        // Include the initial endpoint, then the exact samples owned by IntegrationBase.
        imu<<i<<",-1,"<<Headers[i]<<",0,"<<p.linearized_acc.x()<<','<<p.linearized_acc.y()<<','<<p.linearized_acc.z()<<','
            <<p.linearized_gyr.x()<<','<<p.linearized_gyr.y()<<','<<p.linearized_gyr.z()<<'\n';
        for(size_t k=0;k<p.dt_buf.size();++k) {
            const auto &a=p.acc_buf[k];const auto &gyr=p.gyr_buf[k];
            imu<<i<<','<<k<<','<<Headers[i]<<','<<p.dt_buf[k]<<','<<a.x()<<','<<a.y()<<','<<a.z()<<','
                <<gyr.x()<<','<<gyr.y()<<','<<gyr.z()<<'\n';
        }
    }
    initializationCandidateFeatures=features.str();initializationCandidateImu=imu.str();
    if(capture_window) {
        const std::string directory=OUTPUT_FOLDER+"/initialization_windows";
        if(mkdir(directory.c_str(),0755)!=0 && errno!=EEXIST)throw std::runtime_error("cannot create window capture directory");
        std::ostringstream name;name<<std::setprecision(17)<<Headers[frame_count];
        std::ofstream feature_file(directory+"/"+name.str()+"_features.csv"),imu_file(directory+"/"+name.str()+"_imu.csv");
        if(!feature_file || !imu_file)throw std::runtime_error("cannot persist fixed initialization window");
        feature_file<<initializationCandidateFeatures;imu_file<<initializationCandidateImu;
    } else if(initializationAttempt==1) {
        std::ofstream feature_file(OUTPUT_FOLDER+"/initialization_first_features.csv");
        std::ofstream imu_file(OUTPUT_FOLDER+"/initialization_first_imu.csv");
        if(!feature_file || !imu_file)throw std::runtime_error("cannot open initialization input diagnostics");
        feature_file<<initializationCandidateFeatures;imu_file<<initializationCandidateImu;
    }
}

void Estimator::writeInitializationEvent(const char *event,bool accepted,double elapsedMs) {
    if(!DIAGNOSTICS)return;
    if(!initializationEvents.is_open()) {
        initializationEvents.open(OUTPUT_FOLDER+"/initialization_events.csv");
        initializationStates.open(OUTPUT_FOLDER+"/initialization_states.csv");
        if(!initializationEvents || !initializationStates)throw std::runtime_error("cannot open common initialization diagnostics");
        initializationEvents<<"segment,attempt,event,structureless,accepted,reason,image_time,oldest_image_time,span_s,elapsed_ms,monotonic_s,tracks,g_norm,newest_speed_mps,newest_ba_norm,newest_bg_norm,finite_states\n"<<std::setprecision(17);
        initializationStates<<"segment,attempt,event,frame,image_time,px,py,pz,qw,qx,qy,qz,vx,vy,vz,bax,bay,baz,bgx,bgy,bgz\n"<<std::setprecision(17);
    }
    std::string reason=initializationReason;for(char &c:reason)if(c==',' || c=='\n' || c=='\r')c=' ';
    bool finite=false;
    if(accepted) {
        finite=g.allFinite();for(int i=0;i<=frame_count;++i)
            finite=finite && Ps[i].allFinite() && Rs[i].allFinite() && Vs[i].allFinite() && Bas[i].allFinite() && Bgs[i].allFinite();
    }
    const double monotonic=std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
    initializationEvents<<diagnosticsSegment<<','<<initializationAttempt<<','<<event<<','<<structureless::options.enabled<<','<<accepted<<','<<reason<<','
        <<Headers[frame_count]<<','<<Headers[0]<<','<<Headers[frame_count]-Headers[0]<<','<<elapsedMs<<','<<monotonic<<','<<f_manager.feature.size()<<',';
    if(accepted)initializationEvents<<g.norm()<<','<<Vs[frame_count].norm()<<','<<Bas[frame_count].norm()<<','<<Bgs[frame_count].norm()<<','<<finite;
    else initializationEvents<<",,,,";
    initializationEvents<<'\n';initializationEvents.flush();
    if(accepted) {
        if(std::string(event)=="initializer" && !initializationCandidateFeatures.empty()) {
            std::ofstream feature_file(OUTPUT_FOLDER+"/initialization_accepted_features.csv");
            std::ofstream imu_file(OUTPUT_FOLDER+"/initialization_accepted_imu.csv");
            if(!feature_file || !imu_file)throw std::runtime_error("cannot persist accepted PRE-solve window");
            feature_file<<initializationCandidateFeatures;imu_file<<initializationCandidateImu;
        }
        for(int i=0;i<=frame_count;++i) {
            const Eigen::Quaterniond q(Rs[i]);
            initializationStates<<diagnosticsSegment<<','<<initializationAttempt<<','<<event<<','<<i<<','<<Headers[i]<<','
                <<Ps[i].x()<<','<<Ps[i].y()<<','<<Ps[i].z()<<','<<q.w()<<','<<q.x()<<','<<q.y()<<','<<q.z()<<','
                <<Vs[i].x()<<','<<Vs[i].y()<<','<<Vs[i].z()<<','<<Bas[i].x()<<','<<Bas[i].y()<<','<<Bas[i].z()<<','
                <<Bgs[i].x()<<','<<Bgs[i].y()<<','<<Bgs[i].z()<<'\n';
        }
        initializationStates.flush();
    }
}
