// Known zero-speed anchor, biases, moving segment and 48 positive depths.
#include "../src/initial/structureless_internal.h"
#include <iostream>
#include <stdexcept>

using namespace structureless;
using V=Eigen::Vector3d;

static Options config(const std::string &yaml) {
    cv::FileStorage fs("%YAML:1.0\nstructureless_initialization: 1\n"+yaml,
                       cv::FileStorage::READ|cv::FileStorage::MEMORY);
    readOptions(fs);
    return options;
}

int main() {
    const auto hybrid=config("structureless_init_rest_first: 1\nstructureless_init_rest_min_excitation: 1.2\n");
    const auto dynamic=config("");
    if(!hybrid.rest_first || hybrid.rest_min_excitation!=1.2 || dynamic.rest_first ||
       dynamic.rest_min_excitation!=1.)return 1;
    for(const auto &invalid:{"structureless_init_rest_first: 2\n","structureless_init_rest_min_excitation: -1\n"}) {
        try {config(invalid);return 2;} catch(const std::runtime_error &) {}
    }

    Input in;
    in.focal_length=400.;
    const V zero=V::Zero(),g(0,0,in.gravity_norm),ba(0,0,.12),bg(.01,-.015,.02);
    std::vector<V> pos{zero};
    Preintegrations pre;
    V v=zero,x=zero,prev=zero;
    in.times.push_back(0.);
    for(int k=0;k<10;++k) {
        pre.emplace_back(new IntegrationBase(g+ba+prev,bg,zero,zero));
        for(int j=0;j<10;++j) {
            const V a(k<5?0.:3.,0.,0.);
            pre.back()->push_back(.01,g+ba+a,bg);
            const V f=.5*(a+prev);x+=.01*v+.00005*f;v+=.01*f;prev=a;
        }
        pos.push_back(x);in.times.push_back(.1*(k+1));in.intervals.push_back(pre.back().get());
    }
    for(int i=0;i<48;++i) {
        V world((i%8-3.5)*.25,(i/8-2.5)*.2,3.+.1*(i%5));
        Track tr;tr.id=i;
        for(int k=0;k<=10;++k) {
            V p=world-pos[k];tr.observations.push_back({k,p/p.z()});
        }
        in.tracks.push_back(tr);
    }
    auto ok=initialize(in,hybrid);
    if(!ok.success || ok.stage!="static_accepted" || ok.rest_reason!=ok.stage || ok.valid_depths!=48 ||
       (ok.states.back().position()-x).norm()>1e-8 || (ok.states.back().velocity()-v).norm()>1e-8 ||
       (ok.states.front().ba()-ba).norm()>1e-8 || (ok.states.front().bg()-bg).norm()>1e-8 ||
       ok.states[5].velocity().norm()>1e-8 || ok.refinement_solved)return 3;

    // Inertial excitation without translational image motion cannot establish depth.
    auto still=in;
    for(auto &tr:still.tracks)for(auto &ob:tr.observations)ob.point=tr.observations.front().point;
    Result rejected;
    if(tryRestSeed(still,hybrid,rejected) || rejected.reason!="no_translational_parallax")return 4;

    in.tracks.resize(10);
    const auto fallback=initialize(in,hybrid),control=initialize(in,dynamic);
    if(fallback.rest_reason!="few_old_tracks" || !control.rest_reason.empty() ||
       fallback.stage!="official_drt_l" || fallback.stage!=control.stage ||
       fallback.reason!="insufficient_upstream_tracks" || fallback.reason!=control.reason ||
       fallback.success || control.success || !fallback.states.empty() || pre.front()->linearized_bg.norm()!=0.)return 5;
    in.times[1]=in.times[0];
    auto invalid=initialize(in,hybrid);
    if(invalid.success || !invalid.rest_reason.empty() || invalid.reason!="invalid_image_times")return 6;
    std::cout<<"Static handoff, same-window DRT fallback, shared rejection and config compatibility passed.\n";
}
