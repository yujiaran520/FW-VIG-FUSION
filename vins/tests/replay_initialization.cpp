// Read the frozen common feature/IMU diagnostic; never read GT during solving.
#include "../src/initial/structureless_internal.h"
#include "../src/factor/integration_base.h"
#include "../src/estimator/parameters.h"
#include "../src/factor/flapping_model.h"
#include "../src/utility/utility.h"
#include <opencv2/core/eigen.hpp>
#include <fstream>
#include <sstream>
#include <iostream>
#include <iomanip>
#include <memory>

std::vector<double> parse(const std::string &line) {
    std::istringstream stream(line);std::string item;std::vector<double> values;
    while(std::getline(stream,item,','))values.push_back(std::stod(item));return values;
}
int main(int argc,char **argv) {
    try {
        if(argc<5 || argc>7)throw std::runtime_error("usage: replay_initialization CONFIG INPUT_DIRECTORY OUTPUT_PREFIX REFINE_0_OR_1 [RAW_SEED_STATES_CSV|-] [DRT_MODE_0_L_OR_1_T]");
        // Do NOT call readParameters: it opens/truncates output_path/vio.csv.
        // This audit tool is deliberately limited to explicit EuRoC calibration.
        cv::FileStorage fs(argv[1],cv::FileStorage::READ);
        if(!fs.isOpened())throw std::runtime_error("cannot read replay config");
        for(const auto *key:{"imu_allan","kalibr_imu","kalibr_camera"})
            if(!fs[key].empty())throw std::runtime_error("replay needs explicit noise/extrinsic values, not external calibration files");
        auto noise=[&](const char *key) {
            const auto node=fs[key];Eigen::Vector3d value;
            if(node.isSeq() && node.size()==3)for(int i=0;i<3;++i)value[i]=double(node[i]);
            else if(node.isInt() || node.isReal())value.setConstant(double(node));
            else throw std::runtime_error("invalid replay noise");
            if(!value.allFinite() || (value.array()<=0.).any())throw std::runtime_error("nonpositive replay noise");
            return value;
        };
        ACC_N=noise("acc_n");ACC_W=noise("acc_w");GYR_N=noise("gyr_n");GYR_W=noise("gyr_w");
        IMU_NOISE_IS_DENSITY=fs["imu_noise_is_density"].empty()?0:int(fs["imu_noise_is_density"]);
        if(IMU_NOISE_IS_DENSITY!=0 && IMU_NOISE_IS_DENSITY!=1)throw std::runtime_error("invalid noise convention");
        structureless::readOptions(fs);structureless::Input input;cv::Mat transform;
        fs["body_T_cam0"]>>transform;
        if(transform.rows!=4 || transform.cols!=4)throw std::runtime_error("invalid replay extrinsic");
        Eigen::Matrix4d extrinsic;cv::cv2eigen(transform,extrinsic);
        input.camera_rotation=extrinsic.block<3,3>(0,0);input.camera_translation=extrinsic.block<3,1>(0,3);
        input.focal_length=fs["focal_length"].empty()?460.:double(fs["focal_length"]);
        input.gravity_norm=double(fs["g_norm"]);G=Eigen::Vector3d(0.,0.,input.gravity_norm);
        const auto limits=fs["imu_clipping_limits"];
        if(!limits.empty()) {
            if(!limits.isSeq() || limits.size()!=6)throw std::runtime_error("invalid replay clipping limits");
            for(int i=0;i<6;++i)input.clipping_limits[i]=double(limits[i]);
        }
        std::string directory=argv[2],prefix=argv[3],line;
        std::ifstream features(directory+"/initialization_first_features.csv"),imu(directory+"/initialization_first_imu.csv");
        if(!features || !imu)throw std::runtime_error("missing fixed input CSV");
        std::map<int,structureless::Track> tracks;std::map<int,double> times;
        std::vector<int> track_order;
        std::getline(features,line);
        while(std::getline(features,line)) {
            auto v=parse(line);if(v.size()!=6)throw std::runtime_error("bad feature row");
            int id=v[0],frame=v[1];
            if(!tracks.count(id))track_order.push_back(id);
            auto &track=tracks[id];track.id=id;
            track.observations.push_back({frame,Eigen::Vector3d(v[3],v[4],v[5])});
            if(times.count(frame) && std::abs(times[frame]-v[2])>1e-7)throw std::runtime_error("frame time inconsistent");
            times[frame]=v[2];
        }
        for(const auto &pair:times) {
            if(pair.first!=static_cast<int>(input.times.size()))throw std::runtime_error("missing frame timestamp");
            input.times.push_back(pair.second);
        }
        // Match the live feature manager / original adapter's insertion order.
        // DRT uses an unordered feature map; sorting IDs changes floating-point
        // accumulation order even when the observation set is identical.
        for(int id:track_order)input.tracks.push_back(tracks.at(id));
        std::vector<std::unique_ptr<IntegrationBase>> pre;std::getline(imu,line);
        while(std::getline(imu,line)) {
            auto v=parse(line);if(v.size()!=10)throw std::runtime_error("bad imu row");
            const int interval=v[0],sample=v[1];const Eigen::Vector3d acc(v[4],v[5],v[6]),gyr(v[7],v[8],v[9]);
            if(sample==-1) {
                if(interval!=static_cast<int>(pre.size())+1)throw std::runtime_error("missing interval endpoint");
                pre.emplace_back(new IntegrationBase(acc,gyr,Eigen::Vector3d::Zero(),Eigen::Vector3d::Zero()));
            } else {
                if(interval!=static_cast<int>(pre.size()) || sample!=static_cast<int>(pre.back()->dt_buf.size()))
                    throw std::runtime_error("nonsequential IMU samples");
                pre.back()->push_back(v[3],acc,gyr);
            }
        }
        for(const auto &p:pre)input.intervals.push_back(p.get());
        auto controls=structureless::options;
        const std::string refine_arg=argv[4];
        if(refine_arg!="0" && refine_arg!="1")throw std::runtime_error("REFINE must be 0 or 1");
        controls.refine=refine_arg=="1";
        if(argc==7) {
            const std::string mode=argv[6];
            if(mode!="0" && mode!="1")throw std::runtime_error("DRT_MODE must be 0 (L) or 1 (T)");
            controls.drt_mode=mode=="1"?1:0;
        }
        const bool imported=argc>=6 && std::string(argv[5])!="-";
        controls.validate();
        structureless::Result result;double imported_gravity_norm=0.,gravity_projection=0.;
        if(!imported) {
            result=structureless::initialize(input,controls);
            imported_gravity_norm=result.seed_gravity_input_norm;gravity_projection=result.seed_gravity_projection_mps2;
        }
        else {
            // Diagnostic-only import of an algorithm candidate, NEVER GT. This
            // permits BA on the exact exported seed, with no second gyro solve.
            controls.validate();std::ifstream seed(argv[5]);
            if(!seed || !controls.refine)throw std::runtime_error("seed import needs readable raw candidate and REFINE=1");
            std::getline(seed,line);
            while(std::getline(seed,line)) {
                const auto v=parse(line);const size_t i=result.states.size();
                if(v.size()!=21 || i>=input.times.size() || int(v[0])!=int(i) || std::abs(v[1]-input.times[i])>1e-7)
                    throw std::runtime_error("imported seed frame/timestamp mismatch");
                structureless::State s;
                for(int k=0;k<3;++k)s.p[k]=v[k+2];
                s.q={{v[6],v[7],v[8],v[5]}};
                for(int k=0;k<9;++k)s.sb[k]=v[k+9];
                const Eigen::Vector3d g(v[18],v[19],v[20]);
                if(!s.position().allFinite() || !s.velocity().allFinite() || !s.ba().allFinite() || !s.bg().allFinite() || !s.rotation().coeffs().allFinite() || std::abs(s.rotation().norm()-1.)>1e-6 || !g.allFinite() || !std::isfinite(g.norm()) || g.norm()<=0.)
                    throw std::runtime_error("invalid imported candidate state");
                if(i && (g-result.gravity).norm()>1e-9)throw std::runtime_error("inconsistent imported gravity");
                result.gravity=g;result.states.push_back(s);
            }
            if(result.states.size()!=input.times.size() || input.intervals.size()+1!=input.times.size())throw std::runtime_error("incomplete imported candidate/input");
            // The fixed-norm manifold must start on its configured sphere.
            // Preserve the algorithm's own direction and untouched seed CSV;
            // expose the projection, never use GT to construct the initial state.
            imported_gravity_norm=result.gravity.norm();
            gravity_projection=std::abs(imported_gravity_norm-input.gravity_norm);
            result.gravity*=input.gravity_norm/imported_gravity_norm;
            structureless::Preintegrations private_pre;
            for(size_t k=0;k<input.intervals.size();++k) {
                if(std::abs(input.intervals[k]->sum_dt-(input.times[k+1]-input.times[k]))>1e-6)throw std::runtime_error("invalid imported input interval");
                private_pre.emplace_back(new IntegrationBase(*input.intervals[k]));
            }
            result.seed_solved=true;result.gyro_bias=result.states.front().bg();
            const auto begin=structureless::Clock::now();
            if(structureless::refine(input,controls,private_pre,result) && structureless::validateHandoff(input,controls,result)) {
                result.success=true;result.stage="accepted";result.reason="accepted";
            }
            result.total_ms=structureless::milliseconds(begin);
        }
        std::ofstream summary(prefix+"_result.csv"),states(prefix+"_states.csv");
        if(!summary || !states)throw std::runtime_error("cannot open replay output");
        bool candidate_available=result.seed_solved && (!controls.refine || result.refinement_solved) && result.states.size()==input.times.size() && result.gravity.allFinite() && result.gravity.norm()>0.;
        for(const auto &s:result.states)candidate_available=candidate_available && s.position().allFinite() && s.velocity().allFinite() && s.ba().allFinite() && s.bg().allFinite() && s.rotation().coeffs().allFinite() && std::abs(s.rotation().norm()-1.)<1e-6;
        summary<<"accepted,stage,reason,total_ms,gyro_ms,refinement_ms,gyro_bx,gyro_by,gyro_bz,gyro_passes,joint_passes,gyro_step,acc_step,visual_rms,imu_rms,condition,depths,seed_solved,refinement_solved,candidate_available,seed_imported,seed_gravity_input_norm,seed_gravity_projection_mps2,seed_backend,refinement_backend,drt_mode,native_converged,solver_termination\n"<<std::setprecision(17)
            <<result.success<<','<<result.stage<<','<<result.reason<<','<<result.total_ms<<','<<result.gyro_ms<<','<<result.refinement_ms<<','
            <<result.gyro_bias.x()<<','<<result.gyro_bias.y()<<','<<result.gyro_bias.z()<<','<<result.gyro_passes<<','<<result.joint_passes<<','
            <<result.gyro_step<<','<<result.acc_step<<','<<result.visual_rms<<','<<result.imu_rms<<','<<result.data_condition<<','<<result.valid_depths<<','
            <<result.seed_solved<<','<<result.refinement_solved<<','<<candidate_available<<','<<imported<<','<<imported_gravity_norm<<','<<gravity_projection<<','<<(imported?"imported_candidate":structureless::seedBackend(controls))
            <<','<<(controls.refine?structureless::refinementBackend():"none")<<','<<controls.drt_mode<<','<<result.native_converged<<','<<result.solver_termination<<'\n';
        states<<"frame,image_time,px,py,pz,qw,qx,qy,qz,vx,vy,vz,bax,bay,baz,bgx,bgy,bgz,gx,gy,gz\n"<<std::setprecision(17);
        // Raw local-IMU coordinates, shared gravity/yaw normalization in the scorer.
        if(candidate_available)for(size_t i=0;i<result.states.size();++i) {
            auto s=result.states[i];
            const Eigen::Vector3d g=result.gravity;
            states<<i<<','<<input.times[i]<<','<<s.p[0]<<','<<s.p[1]<<','<<s.p[2]<<','
                <<s.q[3]<<','<<s.q[0]<<','<<s.q[1]<<','<<s.q[2];
            for(double value:s.sb)states<<','<<value;
            states<<','<<g.x()<<','<<g.y()<<','<<g.z()<<'\n';
        }
        std::cout<<"FIXED INPUT "<<result.stage<<'/'<<result.reason<<" gyro="<<result.gyro_bias.transpose()<<'\n';
        return 0; // rejection is data, not a harness failure
    } catch(const std::exception &error) {std::cerr<<error.what()<<'\n';return 1;}
}
