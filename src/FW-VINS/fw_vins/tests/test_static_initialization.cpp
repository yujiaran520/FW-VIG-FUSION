#include "../src/initial/static_initializer.h"
#include "../src/initial/structureless_internal.h"
#include "../src/estimator/estimator.h"
#include <iostream>
#include <stdexcept>

using namespace structureless;
using Vec = Eigen::Vector3d;

static Options config(const std::string &yaml, bool enable_dynamic = true) {
    cv::FileStorage fs("%YAML:1.0\nstructureless_initialization: " + std::to_string(enable_dynamic) + "\n" + yaml,
                       cv::FileStorage::READ | cv::FileStorage::MEMORY);
    readOptions(fs);
    return options;
}

int main() {
    const auto hybrid = config("");
    const auto dynamic = config("structureless_init_static_fallback: 0\n");
    const auto disabled = config("structureless_init_static_fallback: 1\n", false);
    if (!hybrid.static_fallback || dynamic.static_fallback || hybrid.static_window_s != 2. ||
        disabled.enabled || !disabled.static_fallback ||
        config("structureless_init_rest_first: 0\n").static_fallback ||
        !config("structureless_init_rest_first: 0\nstructureless_init_static_fallback: 1\n").static_fallback)
        return 1;
    for (const auto &invalid : {"structureless_init_static_fallback: 2\n", "structureless_init_rest_first: 1\n",
                                "structureless_init_static_window_s: -1\n"}) {
        try { config(invalid); return 2; } catch (const std::runtime_error &) {}
    }

    Input in;
    in.focal_length = 400.;
    const Vec zero = Vec::Zero(), g(0, 0, in.gravity_norm), ba(0, 0, .12), bg(.01, -.015, .02);
    Vec position = zero, velocity = zero, prev = zero;
    std::vector<Vec> positions{position};
    Preintegrations pre;
    in.times.push_back(0.);
    for (int k = 0; k < 20; ++k) {
        pre.emplace_back(new IntegrationBase(g + ba + prev, bg, zero, zero));
        for (int j = 0; j < 10; ++j) {
            const Vec a(k < 10 ? 0. : (j % 2 ? 4. : 0.), 0., 0.);
            pre.back()->push_back(.01, g + ba + a, bg);
            const Vec mid = .5 * (a + prev);
            position += .01 * velocity + .00005 * mid;
            velocity += .01 * mid;
            prev = a;
        }
        positions.push_back(position);
        in.times.push_back(.1 * (k + 1));
        in.intervals.push_back(pre.back().get());
    }

    std::vector<StaticInitializer::Features> pixels(in.times.size());
    for (int i = 0; i < 48; ++i) {
        const Vec world((i % 8 - 3.5) * .25, (i / 8 - 2.5) * .2, 3. + .1 * (i % 5));
        Track track;
        track.id = i;
        // Valid multi-view landmarks, but no adjacent matches for the dynamic seed.
        for (int k = i % 2; k <= 20; k += 2) {
            const Vec point = (world - positions[k]).eval();
            track.observations.push_back({k, point / point.z()});
            pixels[k].emplace(i, point.head<2>() * (in.focal_length / point.z()));
        }
        in.tracks.push_back(std::move(track));
    }
    StaticInitializer history, stationary;
    for (size_t i = 0; i < in.times.size(); ++i) {
        history.addFrame(in.times[i], pixels[i], i ? pre[i-1].get() : nullptr, hybrid);
        StaticInitializer::Features unchanged;
        for (const auto &entry : pixels[i])
            unchanged.emplace(entry.first, (entry.first % 2 ? pixels[1] : pixels[0]).at(entry.first));
        stationary.addFrame(in.times[i], std::move(unchanged), i ? pre[i-1].get() : nullptr, hybrid);
    }
    const auto off = initialize(in, dynamic, &history);
    const auto module_off = initialize(in, disabled, &history);
    if (off.success || off.reason != "insufficient_adjacent_matches" || !off.static_status.empty() ||
        module_off.success || !module_off.static_status.empty())
        return 3;

    Input no_depths = in;
    no_depths.tracks.clear();
    const auto pending = initialize(no_depths, hybrid, &history);
    if (pending.success || !std::isfinite(pending.static_seed_time) ||
        pending.static_status != "insufficient_handoff_depths" || !pending.states.empty())
        return 4;
    const auto accepted = initialize(in, hybrid, &history);
    if (!accepted.success || accepted.stage != "static_accepted" || accepted.valid_depths != 48 ||
        accepted.dynamic_rejection != "official_drt_l/insufficient_adjacent_matches" ||
        accepted.static_seed_time != 1. ||
        (accepted.states.back().position() - position).norm() > 1e-8 ||
        (accepted.states.back().velocity() - velocity).norm() > 1e-8 ||
        (accepted.states.front().ba() - ba).norm() > 1e-8 ||
        (accepted.states.front().bg() - bg).norm() > 1e-8)
        return 5;
    const auto no_transition = initialize(in, hybrid, &stationary);
    if (no_transition.success || no_transition.static_status != "no_visual_still_to_motion")
        return 6;
    in.times[1] = in.times[0];
    const auto malformed = initialize(in, hybrid, &history);
    if (malformed.success || malformed.reason != "invalid_image_times" || !malformed.static_status.empty())
        return 7;
    history.reset();
    in.times[1] = .1;
    const auto reset = initialize(in, hybrid, &history);
    if (reset.success || reset.static_status != "static_history_out_of_sync")
        return 8;

    // A low-parallax dynamic window may still contain an old frame outside the
    // validated stationary interval. Commit consecutive recent frames only on static success.
    FwVinsEstimator estimator;
    G = g;
    FOCAL_LENGTH = in.focal_length;
    options = hybrid;
    options.diagnostics = false;
    estimator.ric[0].setIdentity();
    estimator.frame_count = WINDOW_SIZE;
    estimator.Headers[0] = -10.;
    for (int i = 1; i <= WINDOW_SIZE; ++i)
        estimator.Headers[i] = in.times[in.times.size() - 1 - WINDOW_SIZE + i];
    for (size_t k = 0; k < in.times.size(); ++k) {
        map<int, vector<pair<int, Eigen::Matrix<double, 7, 1>>>> image;
        StaticInitializer::Features observations;
        for (int i = 0; i < 48; ++i) {
            const Vec point = Vec((i % 8 - 3.5) * .25, (i / 8 - 2.5) * .2, 3. + .1 * (i % 5)) - positions[k];
            const Eigen::Vector2d normalized = point.head<2>() / point.z();
            const Eigen::Vector2d pixel = normalized * FOCAL_LENGTH;
            Eigen::Matrix<double, 7, 1> observation;
            observation << normalized.x(), normalized.y(), 1., pixel.x(), pixel.y(), 0., 0.;
            image[i].emplace_back(0, observation);
            observations.emplace(i, pixel);
        }
        auto &frame = estimator.all_image_frame.emplace(in.times[k], ImageFrame(image, in.times[k])).first->second;
        frame.pre_integration = k ? new IntegrationBase(*pre[k-1]) : nullptr;
        estimator.staticInitializer.addFrame(in.times[k], std::move(observations), frame.pre_integration, hybrid);
    }
    const bool rebased = estimator.initializeMonocularInertial() &&
                         estimator.Headers[0] == 1. && estimator.Headers[WINDOW_SIZE] == 2. &&
                         estimator.f_manager.getFeatureCount() == 48 &&
                         estimator.pre_integrations[1] && estimator.all_image_frame.at(1.).is_key_frame;
    estimator.clearState();
    if (!rebased)
        return 9;
    std::cout << "Dynamic-first ordering, postponed handoff, and chronological window recovery verified.\n";
}
