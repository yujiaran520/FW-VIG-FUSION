"""Dataset YAML common/classical sections -> one validated ROS matcher contract.

Legacy flat classical mappings remain readable for frozen experiment protocols.
New common mappings reject mixed/duplicate fields instead of silently overriding.
"""
from dataclasses import asdict

from fw_vps.alignment import AlignmentOptions, validate_alignment_parameters
from fw_vps.kernel import KernelOptions
from fw_vps.matching import Options


CLASSICAL_KEYS = {'detector', 'hamming_backend', 'akaze_threshold',
                  'sift_contrast_threshold', 'max_features', 'ratio_threshold'}
GROUPS = {
    'schedule': {'match_interval_ms', 'opencv_threads'},
    'image': {'roi_size', 'query_scale', 'clahe_clip_limit'},
    'search': set(asdict(AlignmentOptions())),
    'template': {k.removeprefix('kernel_') for k in asdict(KernelOptions())},
    'quality': {'min_inliers', 'min_inlier_ratio', 'ransac_threshold_px', 'min_inlier_coverage',
        'max_jacobian_condition', 'scale_tolerance_factor', 'max_center_extrapolation_ratio',
        'confirmation_frames', 'max_confirmation_gap_s', 'max_ground_speed_m_s',
        'position_jump_slack_m', 'position_covariance_xy'},
}


def matcher_parameters(vps):
    values = {k:v for k,v in asdict(Options()).items() if k != 'expected_scale'}
    values.update(asdict(KernelOptions()))
    values.update({'alignment_'+k:v for k,v in asdict(AlignmentOptions()).items()})
    values.update(match_interval_ms=1000., opencv_threads=0, roi_size=0,
        confirmation_frames=2, max_confirmation_gap_s=3., max_ground_speed_m_s=15.,
        position_jump_slack_m=10., position_covariance_xy=2.)
    classical = vps.get('classical', {})
    if not isinstance(classical, dict):
        raise ValueError('vps.classical must be a mapping')
    validate_alignment_parameters(classical)
    if 'common' not in vps:
        unknown = set(classical)-set(values)
        if unknown:
            raise ValueError('Unknown legacy VPS matcher fields: '+', '.join(sorted(unknown)))
        values.update(classical)
    else:
        common = vps['common']
        if not isinstance(common, dict):
            raise ValueError('vps.common must be a mapping')
        unknown = set(common)-set(GROUPS)-{'prediction'}
        if unknown:
            raise ValueError('Unknown vps.common groups: '+', '.join(sorted(unknown)))
        unknown = set(classical)-CLASSICAL_KEYS
        if unknown:
            raise ValueError('vps.classical only accepts traditional fields; move shared fields to vps.common: '+', '.join(sorted(unknown)))
        for group, allowed in GROUPS.items():
            fields = common.get(group, {})
            if not isinstance(fields, dict):
                raise ValueError('vps.common.'+group+' must be a mapping')
            unknown = set(fields)-allowed
            if unknown:
                raise ValueError('Unknown vps.common.'+group+' fields: '+', '.join(sorted(unknown)))
            prefix = 'alignment_' if group == 'search' else 'kernel_' if group == 'template' else ''
            values.update({prefix+k:v for k,v in fields.items()})
        values.update(classical)
    Options(**{k:values[k] for k in asdict(Options()) if k != 'expected_scale'}).validate()
    KernelOptions(**{k:values[k] for k in asdict(KernelOptions())}).validate()
    AlignmentOptions(**{k:values['alignment_'+k] for k in asdict(AlignmentOptions())}).validate()
    if values['query_scale'] != 1.:
        raise ValueError('Current shared VPS query_scale must equal 1.0')
    return values
