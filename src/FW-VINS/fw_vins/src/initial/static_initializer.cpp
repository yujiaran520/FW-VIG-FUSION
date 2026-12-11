#include "static_initializer.h"
#include "structureless_internal.h"
#include <algorithm>
#include <cmath>

namespace structureless {
namespace {

struct ImuStats {
    int count = 0;
    Eigen::Vector3d acc = Eigen::Vector3d::Zero(), gyr = Eigen::Vector3d::Zero();
    double acc_squared = 0.;

    void add(const Eigen::Vector3d &a, const Eigen::Vector3d &w) {
        ++count;
        acc += a;
        gyr += w;
        acc_squared += a.squaredNorm();
    }

    double accStd() const {
        return std::sqrt(std::max(0., (acc_squared - acc.squaredNorm() / count) / (count - 1)));
    }
};

bool intervalUsable(const IntegrationBase *interval, double span, const Input &in, const Options &o) {
    if (!interval || std::abs(interval->sum_dt - span) > 1e-6 ||
        !std::isfinite(interval->sum_dt) || interval->dt_buf.empty() ||
        interval->dt_buf.size() != interval->acc_buf.size() || interval->dt_buf.size() != interval->gyr_buf.size() ||
        !sampleUsable(in, o, interval->linearized_acc, interval->linearized_gyr))
        return false;
    for (size_t i = 0; i < interval->dt_buf.size(); ++i) {
        const double dt = interval->dt_buf[i];
        if (!std::isfinite(dt) || dt <= 0. || dt > .065 ||
            !sampleUsable(in, o, interval->acc_buf[i], interval->gyr_buf[i]))
            return false;
    }
    return true;
}

} // namespace

void StaticInitializer::addFrame(double time, Features features, const IntegrationBase *interval, const Options &o) {
    if (!std::isfinite(time) || (!frames_.empty() && time <= frames_.back().time))
        reset();
    if (!std::isfinite(time))
        return;
    std::unique_ptr<IntegrationBase> saved;
    if (!frames_.empty() && interval)
        saved.reset(new IntegrationBase(*interval));
    frames_.push_back({time, std::move(features), std::move(saved)});
    const double oldest = time - o.static_window_s - o.static_seed_max_age_s;
    while (frames_.size() > 1 && frames_[1].time < oldest)
        frames_.pop_front();
}

void StaticInitializer::reset() {
    frames_.clear();
    stationary_start_ = anchor_time_ = std::numeric_limits<double>::quiet_NaN();
    anchor_ = State{};
}

bool StaticInitializer::findStationaryAnchor(const Input &in, const Options &o, Result &r) {
    const double end = frames_.back().time;
    auto lower = [&](double time) {
        return std::lower_bound(frames_.begin(), frames_.end(), time,
                                [](const Frame &frame, double t) { return frame.time < t; });
    };
    const auto first = lower(end - o.static_window_s);
    const auto split = lower(end - .5 * o.static_window_s);
    if (end - frames_.front().time < o.static_window_s || first == split || split == frames_.end() ||
        split->time - first->time < .4 * o.static_window_s || end - split->time < .4 * o.static_window_s)
        return fail(r, "waiting_for_static_history");

    auto disparity = [&](decltype(first) start, decltype(first) stop, double &mean) {
        struct Endpoints { Eigen::Vector2d first, last; int count; };
        std::map<int, Endpoints> tracks;
        for (auto frame = start; frame != stop; ++frame) {
            for (const auto &entry : frame->features) {
                auto inserted = tracks.emplace(entry.first, Endpoints{entry.second, entry.second, 0});
                auto &track = inserted.first->second;
                track.last = entry.second;
                ++track.count;
            }
        }
        int count = 0;
        mean = 0.;
        for (const auto &entry : tracks) {
            const auto &track = entry.second;
            if (track.count < 2)
                continue;
            mean += (track.last - track.first).norm();
            ++count;
        }
        if (count < o.static_min_tracks)
            return false;
        mean /= count;
        return true;
    };
    double older_px, newer_px;
    if (!disparity(first, split + 1, older_px) || !disparity(split, frames_.end(), newer_px))
        return fail(r, "insufficient_static_tracks");
    if (older_px > o.static_max_disparity_px || newer_px <= o.static_max_disparity_px)
        return fail(r, "no_visual_still_to_motion");

    ImuStats older, newer;
    for (auto frame = first + 1; frame != frames_.end(); ++frame) {
        const auto *interval = frame->interval.get();
        if (!intervalUsable(interval, frame->time - (frame - 1)->time, in, o))
            return fail(r, "invalid_static_imu_interval");
        auto &stats = frame <= split ? older : newer;
        for (size_t i = 0; i < interval->dt_buf.size(); ++i)
            stats.add(interval->acc_buf[i], interval->gyr_buf[i]);
    }
    if (older.count < 2 || newer.count < 2 || older.accStd() > o.static_accel_std_thresh ||
        newer.accStd() < o.static_accel_std_thresh)
        return fail(r, "no_inertial_still_to_motion");
    const Eigen::Vector3d acc = older.acc / older.count, bg = older.gyr / older.count;
    if (bg.norm() > .12 || std::abs(acc.norm() - in.gravity_norm) > .55 || acc.norm() < 1e-6)
        return fail(r, "invalid_stationary_anchor");

    // At rest the accelerometer only identifies bias along the measured gravity direction.
    anchor_ = State{};
    Eigen::Map<Eigen::Quaterniond>(anchor_.q.data()) =
        Eigen::Quaterniond::FromTwoVectors(acc, Eigen::Vector3d::UnitZ());
    Eigen::Map<Eigen::Vector3d>(anchor_.sb.data() + 3) = acc - acc.normalized() * in.gravity_norm;
    Eigen::Map<Eigen::Vector3d>(anchor_.sb.data() + 6) = bg;
    stationary_start_ = first->time;
    anchor_time_ = split->time;
    return true;
}

Result StaticInitializer::initialize(const Input &in, const Options &o) {
    Result r;
    r.stage = "static_fallback";
    if (frames_.empty() || frames_.back().time != in.times.back()) {
        fail(r, "static_history_out_of_sync");
        return r;
    }
    if (!std::isfinite(anchor_time_) || in.times.back() - anchor_time_ > o.static_seed_max_age_s) {
        anchor_time_ = std::numeric_limits<double>::quiet_NaN();
        if (!findStationaryAnchor(in, o, r))
            return r;
    }
    r.seed_solved = true;
    r.static_seed_time = anchor_time_;
    if (in.times.front() < stationary_start_) {
        fail(r, "waiting_for_anchored_keyframes");
        return r;
    }

    r.gravity = Eigen::Vector3d::UnitZ() * in.gravity_norm;
    r.gyro_bias = anchor_.bg();
    r.states.reserve(in.times.size());
    State state = anchor_;
    auto target = in.times.begin();
    for (auto frame = frames_.begin(); frame != frames_.end(); ++frame) {
        if (frame->time > anchor_time_) {
            if (!intervalUsable(frame->interval.get(), frame->time - (frame - 1)->time, in, o)) {
                anchor_time_ = std::numeric_limits<double>::quiet_NaN();
                fail(r, "invalid_imu_after_static_anchor");
                return r;
            }
            IntegrationBase interval(*frame->interval);
            interval.repropagate(state.ba(), state.bg());
            const auto rotation = state.rotation();
            const double dt = interval.sum_dt;
            Eigen::Map<Eigen::Vector3d>(state.p.data()) +=
                (state.velocity() * dt + rotation * interval.delta_p - .5 * r.gravity * dt * dt).eval();
            Eigen::Map<Eigen::Vector3d>(state.sb.data()) += rotation * interval.delta_v - r.gravity * dt;
            Eigen::Map<Eigen::Quaterniond>(state.q.data()) = (rotation * interval.delta_q).normalized();
        }
        if (target != in.times.end() && frame->time == *target) {
            r.states.push_back(state);
            ++target;
        }
    }
    if (target != in.times.end()) {
        fail(r, "waiting_for_anchored_keyframes");
        return r;
    }
    // The zero-speed anchor is not a VIO handoff. Retain it while the visual window gains valid depths.
    if (!validateHandoff(in, o, r))
        return r;
    r.success = true;
    r.tracks = static_cast<int>(in.tracks.size());
    r.stage = r.reason = "static_accepted";
    return r;
}

} // namespace structureless
