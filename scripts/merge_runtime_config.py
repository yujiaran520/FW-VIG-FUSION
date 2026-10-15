#!/usr/bin/env python3
"""Replace flat runtime options without reserializing OpenCV camera calibration."""
import argparse
import json
import math
import re
from pathlib import Path
import yaml

OPTION_KEYS = {
    "flapping_preintegration_enabled", "flapping_frequency_hz", "flapping_observer_window_s",
    "flapping_min_frequency_hz", "flapping_max_frequency_hz", "flapping_nuisance_fraction",
    "imu_clipping_limits", "imu_clipping_excess_prior_scale", "diagnostics",
    "flapping_shared_boundary_samples", "ablation_force_oldest_marginalization", "mechanism_diagnostics",
    "acc_n", "gyr_n", "acc_w", "gyr_w", "max_solver_time", "max_num_iterations",
}
OPTION_KEYS |= {"structureless_initialization"} | {
    "structureless_init_" + name for name in (
        "refine", "drt_mode", "diagnostics", "reject_clipped_imu", "min_tracks", "min_pair_tracks",
        "min_span_s", "max_span_s", "min_parallax_px", "min_baseline_m", "pixel_sigma",
        "solver_time_s", "iterations", "relinearizations", "huber_sigma",
        "min_condition_ratio", "max_visual_rms", "max_imu_rms", "min_depth_fraction", "max_speed_mps",
        "max_acc_bias", "max_gyr_bias", "max_acc_bias_step", "max_gyr_bias_step",
        "function_tolerance", "gradient_tolerance", "parameter_tolerance",
    )
}
KEY_LINE = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*):")
LOOP_STRING_KEYS = {"loop_vocabulary_file", "loop_brief_pattern_file", "loop_vins_topic_prefix"}
OPTION_KEYS |= LOOP_STRING_KEYS | {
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
    unknown = set(values) - OPTION_KEYS
    if unknown:
        raise ValueError(f"Unknown overlay options: {sorted(unknown)}; see config/FWAF-VID/README.md")
    for key, value in values.items():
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
            key = match.group(1)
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

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runtime_config", type=Path)
    parser.add_argument("overlay", type=Path, nargs="?", help="explicit user overrides; no default file")
    parser.add_argument("--flapping-enabled", type=int, choices=(0, 1), help="replace only the preintegration switch")
    args = parser.parse_intermixed_args()
    if args.overlay is None and args.flapping_enabled is None:
        parser.error("provide --flapping-enabled or an explicit overlay")
    merged = args.runtime_config.read_text()
    if args.flapping_enabled is not None:
        merged = merge_config_text(merged, f"flapping_preintegration_enabled: {args.flapping_enabled}\n")
    if args.overlay is not None:
        merged = merge_config_text(merged, args.overlay.read_text())
    args.runtime_config.write_text(merged)

if __name__ == "__main__":
    main()
