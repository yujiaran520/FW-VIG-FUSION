#!/usr/bin/env python3
"""Replace flat runtime options without reserializing OpenCV camera calibration."""
import json
import math
import re
import yaml

OPTION_KEYS = {
    "flapping_preintegration_enabled", "flapping_frequency_hz", "flapping_observer_window_s",
    "flapping_min_frequency_hz", "flapping_max_frequency_hz", "flapping_nuisance_fraction",
    "imu_clipping_limits", "imu_clipping_excess_prior_scale", "diagnostics",
    "flapping_shared_boundary_samples", "ablation_force_oldest_marginalization", "mechanism_diagnostics",
    "depth_admission_diagnostics",
    "acc_n", "gyr_n", "acc_w", "gyr_w", "max_solver_time", "max_num_iterations",
    "multiview_seed_enabled", "multiview_seed_min_parallax_px", "multiview_seed_max_reprojection_px",
    "multiframe_svd_enabled", "multiframe_svd_reprojection_px", "multiframe_svd_min_depth_m",
    "multiframe_svd_min_ray_cross_sq",
    "backend_loss_enabled", "imu_loss_scale", "visual_loss_scale",
}
OPTION_KEYS |= {"structureless_initialization"} | {
    "structureless_init_" + name for name in (
        "refine", "drt_mode", "diagnostics", "reject_clipped_imu", "min_tracks", "min_pair_tracks",
        "min_span_s", "max_span_s", "min_parallax_px", "min_baseline_m", "pixel_sigma",
        "solver_time_s", "iterations", "relinearizations", "huber_sigma",
        "min_condition_ratio", "max_visual_rms", "max_imu_rms", "min_depth_fraction", "max_speed_mps",
        "max_acc_bias", "max_gyr_bias", "max_acc_bias_step", "max_gyr_bias_step",
        "function_tolerance", "gradient_tolerance", "parameter_tolerance",
        "rest_first", "rest_max_motion_px", "rest_max_acc_std", "rest_max_gyr_std",
        "rest_min_excitation", "rest_min_parallax_px", "rest_min_baseline_m",
    )
}
KEY_LINE = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*):")
LOOP_STRING_KEYS = {"loop_vocabulary_file", "loop_brief_pattern_file", "loop_vins_topic_prefix"}
LOSS_TYPE_KEYS = {"imu_loss_type", "visual_loss_type"}
LOSS_ALIASES = {"combined_huber_enable": "backend_loss_enabled", "IMU_huber_value": "imu_loss_scale",
                "Visual_huber_value": "visual_loss_scale"}
OPTION_KEYS |= LOSS_TYPE_KEYS | LOOP_STRING_KEYS | {
    "loop_" + name for name in (
        "closure_enabled", "diagnostics", "gpu_brief", "gpu_matching", "skip_first_keyframes",
        "skip_keyframes", "query_results", "temporal_exclusion", "min_keyframe_index", "fast_threshold",
        "hamming_threshold", "min_matches", "pnp_iterations", "solver_iterations", "skip_distance_m",
        "best_score", "secondary_score", "pnp_reprojection_threshold", "pnp_confidence", "max_yaw_deg",
        "max_translation_m", "optimization_interval_s", "solver_time_s", "graph_huber_delta",
    )
}

class UniqueKeyLoader(yaml.SafeLoader):
    pass

def unique_mapping(loader, node):
    result = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node)
        if key in result:
            raise ValueError(f"Duplicate overlay key: {key}")
        result[key] = loader.construct_object(value_node)
    return result

UniqueKeyLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, unique_mapping)

def merge_config_text(base, overlay):
    overlay = re.sub(r"^%YAML:1\.0\s*\n", "", overlay)
    values = yaml.load(overlay, Loader=UniqueKeyLoader)
    if not isinstance(values, dict) or not values:
        raise ValueError("Overlay must contain a nonempty mapping of runtime options")
    canonical = {LOSS_ALIASES.get(k, k): v for k, v in values.items()}
    if len(canonical) != len(values):
        raise ValueError("Overlay sets the same backend loss option by two names")
    values = canonical
    unknown = set(values) - OPTION_KEYS
    if unknown:
        raise ValueError(f"Unknown overlay options: {sorted(unknown)}; see config/FWAF-VID/README.md")
    for key, value in values.items():
        if key in LOSS_TYPE_KEYS:
            if value not in ("none", "huber", "cauchy", "soft_l1"):
                raise ValueError(f"{key} must be none, huber, cauchy or soft_l1")
            continue
        if key in LOOP_STRING_KEYS:
            if not isinstance(value, str):
                raise ValueError(f"{key} must be a string")
            continue
        entries = value if isinstance(value, list) else [value]
        if key == "imu_clipping_limits" and (not isinstance(value, list) or len(value) != 6):
            raise ValueError("imu_clipping_limits must contain six numeric entries")
        if key in {"acc_n", "gyr_n", "acc_w", "gyr_w"} and isinstance(value,list) and len(value)!=3:
            raise ValueError(f"{key} requires a scalar or three entries")
        if key not in {"imu_clipping_limits", "acc_n", "gyr_n", "acc_w", "gyr_w"} and isinstance(value, list):
            raise ValueError(f"{key} must be a numeric scalar")
        if any(type(entry) not in (int, float) or not math.isfinite(entry) for entry in entries):
            raise ValueError(f"{key} must contain finite numeric values")
    seen, replaced, result = set(), set(), []
    for line in base.splitlines(keepends=True):
        match = KEY_LINE.match(line)
        if match:
            key = LOSS_ALIASES.get(match.group(1), match.group(1))
            if key in seen:
                raise ValueError(f"Duplicate base configuration key: {key}")
            seen.add(key)
            if key in values:
                result.append(f"{key}: {json.dumps(values[key], allow_nan=False)}\n")
                replaced.add(key)
                continue
        result.append(line)
    text = "".join(result)
    if text and not text.endswith("\n"):
        text += "\n"
    for key, value in values.items():
        if key not in replaced:
            text += f"{key}: {json.dumps(value, allow_nan=False)}\n"
    return text
