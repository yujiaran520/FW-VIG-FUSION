"""CPU-only matcher contract and regression tests; no model inference."""
from dataclasses import replace

import numpy as np
import pytest

from fw_vps.matching import Options
from fw_vps.onnx_matching import (OnnxMatcher, OnnxOptions, independent_matches,
                                  normalized_keypoints, onnx_parameters)
from fw_vps.kernel import KernelOptions
from fw_vps.alignment import AlignmentStrategy,AlignmentOptions,cache_matcher


class FakeRunner:
    def __init__(self): self.images = []; self.inputs = []

    def extract(self, image):
        self.images.append(image.copy())
        h, w = image.shape
        points = np.float32([[x, y] for y in np.linspace(12, h-13, 8) for x in np.linspace(12, w-13, 8)])
        desc = np.zeros((len(points), 256), np.float32)
        desc[:, 0] = np.arange(len(points))
        return points, np.ones(len(points), np.float32), desc

    def match(self, p0, d0, p1, d1):
        self.inputs.append((p0.copy(), p1.copy()))
        lookup = {v: i for i, v in enumerate(d1[:, 0])}
        pairs = np.int64([[i, lookup[v]] for i, v in enumerate(d0[:, 0]) if v in lookup]).reshape(-1, 2)
        return pairs, np.full(len(pairs), .9, np.float32)


def matcher(**kwargs):
    return OnnxMatcher(Options(**kwargs), OnnxOptions(), FakeRunner())


def test_resize_undo_uses_actual_rounded_sizes_and_never_changes_input():
    m = matcher(query_scale=.5)
    image = np.full((93, 117), 128, np.uint8); before = image.copy()
    features = m.extract(image, query=True)
    expected = (np.array([12., 12.])+.5)*[117/58, 93/46]-.5
    assert features.points[0] == pytest.approx(expected)
    assert features.shape == image.shape and np.array_equal(image, before)
    assert m.runner.images[0].dtype == np.float32
    assert m.runner.images[0].max() == pytest.approx(128/255.)


def test_keypoint_normalization_is_max_dimension_not_individual_axes():
    p = normalized_keypoints(np.array([[0., 0.], [400., 200.], [200., 100.]]), (200, 400))
    assert p == pytest.approx(np.float32([[-1., -.5], [1., .5], [0., 0.]]))
    assert p.dtype == np.float32 and p.flags.c_contiguous


def test_matches_are_independent_thresholded_and_strongest_first():
    pairs, scores = independent_matches(np.int64([[0, 0], [1, 0], [1, 1], [2, 2], [3, 3]]),
        np.array([.8, .9, .7, .5, .1]), 4, 4, .5)
    assert pairs.tolist() == [[1, 0]]
    assert scores.tolist() == [.9]


@pytest.mark.parametrize('pairs,scores', [([[-1, 0]], [.9]), ([[0, 2]], [.9]),
    ([[2, 0]], [.9]), ([[0, 0]], [float('nan')]), ([[0, 0]], [1.1]), ([[0., 0.]], [.9])])
def test_bad_model_output_cannot_count_as_evidence(pairs, scores):
    with pytest.raises(ValueError): independent_matches(np.array(pairs), np.array(scores), 2, 2, .5)


def test_same_final_geometry_gates_and_debug_model_with_lightglue_confidence():
    m = matcher(); image = np.zeros((160, 200), np.uint8)
    m.capture_debug = m.capture_model = True
    m.prepare(image)
    result = m.match(image)
    assert result['result'] == 'accepted_ground_point' and result['inliers'] == 64
    assert result['ref_centre'] == pytest.approx([100., 80.])
    assert result['inlier_match_confidence_mean'] == pytest.approx(.9)
    assert 'inlier_descriptor_margin_mean' not in result
    assert m.last_debug['_inlier_mask'].sum() == 64 and m.last_model['H'].shape == (3, 3)
    m.options = replace(m.options, min_inlier_coverage=.99)
    assert m.match(image)['result'] == 'clustered_inliers'


def test_feature_subsets_restore_global_reference_indices():
    m = matcher(); image = np.zeros((160, 200), np.uint8); m.prepare(image)
    m.capture_model = True
    indices = np.arange(0, 64, 2)
    result = m._estimate(m.extract(image,True),indices,.75)
    assert result['inliers'] == 32
    assert result['target'] == pytest.approx(m.reference.points[indices])


def test_shared_alignment_reuses_one_runner_not_classical_detector():
    m = matcher(); gray = np.zeros((800, 800), np.uint8)
    k = AlignmentStrategy(cache_matcher(m,'synthetic'), gray, KernelOptions(),AlignmentOptions())
    assert isinstance(k.local, OnnxMatcher) and k.local.runner is m.runner
    result = k._match_kernel(np.zeros((160, 200), np.uint8), [100., 80.], [400., 400.], 0., 300)
    assert result['result'] == 'accepted_ground_point'
    assert result['ref_centre'] == pytest.approx([400.75, 400.75], abs=1e-4)
    assert k.base.last_model is not None


def test_onnx_merge_cannot_change_frequency_gates_or_search():
    p = onnx_parameters(dict(onnx=dict(onnx_max_edge=512)))
    assert p['matching_backend'] == 'onnx' and p['hamming_backend'] == 'cpu'
    for key in ('min_inliers', 'min_inlier_ratio', 'match_interval_ms', 'confirmation_frames', 'alignment_budget_ms'):
        assert key not in p
    with pytest.raises(ValueError): onnx_parameters(dict(onnx=dict(min_inliers=8)))


def test_onnx_limits_and_model_paths_fail_before_loading_gpu(tmp_path):
    model = tmp_path/'model.onnx'; model.touch()
    o = OnnxOptions(onnx_superpoint_path=str(model), onnx_lightglue_path=str(model))
    o.validate()
    for changes in (dict(onnx_max_keypoints=16000), dict(onnx_max_edge=10), dict(onnx_max_edge=512.5),
                    dict(onnx_match_threshold=float('nan')), dict(onnx_superpoint_path='missing')):
        with pytest.raises(ValueError): replace(o, **changes).validate()
