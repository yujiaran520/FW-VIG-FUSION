#include "estimator.h"
#include <chrono>
#include <iomanip>

// Runtime event summary only; no dataset windows, feature or state snapshots.
void FwVinsEstimator::writeInitializationEvent(const char *event,bool accepted,double elapsedMs) {
    if(!DIAGNOSTICS)return;
    if(!initializationEvents.is_open()) {
        initializationEvents.open(OUTPUT_FOLDER+"/initialization_events.csv");
        if(!initializationEvents)throw std::runtime_error("cannot open initialization diagnostics");
        initializationEvents<<"segment,attempt,event,structureless,accepted,reason,image_time,oldest_image_time,span_s,elapsed_ms,monotonic_s,tracks,g_norm,newest_speed_mps,newest_ba_norm,newest_bg_norm,finite_states\n"<<std::setprecision(17);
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
}
