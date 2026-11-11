"""Accuracy cannot be replaced by inlier ratio, confirmation, or missing=zero."""
import importlib
from pathlib import Path

import pytest


@pytest.fixture
def report_module(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'experiments'))
    return importlib.import_module('report_strategy_revision')


def row(error=None, valid=True):
    return dict(result='accepted_ground_point' if error is not None else 'too_few_matches',
        reference_valid=valid, reference_error_m=error, processing_ms=100., stages={},
        alignment_attempts=[{}, {}], _reference_hit_delta=1, _reference_miss_delta=1,
        _query_hit_delta=1, _query_miss_delta=1)


def test_no_outputs_are_na_precision_but_zero_coverage(report_module):
    metric = report_module.summarize([row(), row()])
    assert metric['thresholds_m']['10']['position_consistency_precision'] is None
    assert metric['thresholds_m']['10']['correct_output_coverage'] == 0.
    assert metric['reference_error_m'] is None
    assert metric['compute_ms_per_consistent_output_10m'] is None


def test_precision_denominator_is_output_and_coverage_denominator_is_input(report_module):
    metric = report_module.summarize([row(3.), row(15.), row(), row()])
    assert metric['thresholds_m']['10']['position_consistency_precision'] == .5
    assert metric['thresholds_m']['10']['correct_output_coverage'] == .25
    assert metric['confirmation_fraction'] == .5
    assert metric['compute_ms_per_consistent_output_10m'] == 400.
    assert metric['reference_error_m']['rmse'] == pytest.approx((117.)**.5)


def test_invalid_reference_not_counted_as_geographic_failure(report_module):
    metric = report_module.summarize([row(0.), row(1., valid=False)])
    assert metric['evaluable_outputs'] == 1 and metric['evaluable_inputs'] == 1
    assert metric['thresholds_m']['10']['position_consistency_precision'] == 1.


def test_sensitivity_and_original_audit_count(report_module):
    metric = report_module.summarize([row(8.), row(12.)])
    assert metric['thresholds_m']['5']['position_consistency_precision'] == 0.
    assert metric['thresholds_m']['10']['position_consistency_precision'] == .5
    assert metric['thresholds_m']['20']['position_consistency_precision'] == 1.
    assert metric['audit_fraction'] == 1.


def test_non_ros_workers_resolve_missing_node_defaults(report_module):
    from run_strategy_revision import matcher_parameters
    parameters = matcher_parameters({'classical': {'min_inliers': 20, 'min_inlier_ratio': .3}})
    assert parameters['max_confirmation_gap_s'] == 3.
    assert parameters['max_ground_speed_m_s'] == 15.
    assert parameters['position_jump_slack_m'] == 10.
    assert parameters['confirmation_frames'] == 2
    assert parameters['kernel_max_rotation_change_deg'] == 30.
    assert parameters['alignment_max_attempts'] == 3


def test_explicit_confirmation_override_is_not_silently_discarded(report_module):
    from run_strategy_revision import matcher_parameters
    parameters = matcher_parameters({'classical': {'max_confirmation_gap_s': 2., 'opencv_threads': 6}})
    assert parameters['max_confirmation_gap_s'] == 2.
    assert parameters['opencv_threads'] == 6
