import importlib.util
from pathlib import Path

import pytest


SPEC=importlib.util.spec_from_file_location('backend_report',
    Path(__file__).resolve().parents[1]/'experiments/report_backend_comparison.py')
REPORT=importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(REPORT)


def row(stamp,passed=True):
    return dict(stamp=stamp,stamp_ns=int(stamp*1e9),processing_ms=50.,
        result='accepted_ground_point' if passed else 'too_few_inliers',
        single_frame_result='accepted_ground_point' if passed else 'too_few_inliers')


def test_report_separates_fixed_windows_without_counting_the_unsampled_gap():
    result=REPORT.summary([row(120.),row(121.),row(280.)],0.,((120,150),(280,310)))
    assert result['confirmed_output_hz']==pytest.approx(3/60)
    assert result['max_confirmation_gap_s']==30.
    assert result['longest_confirmed_bin_run']==2
    assert result['estimated_end_to_end_p95_ms'] is None


def test_paired_disagreement_counts_do_not_assume_independent_frames():
    a=[row(1.),row(2.),row(3.,False),row(4.,False)]
    b=[row(1.),row(2.,False),row(3.),row(4.,False)]
    assert REPORT.contingency(a,b)==dict(both=1,only_a=1,only_b=1,neither=1)
    with pytest.raises(ValueError,match='samples differ'):
        REPORT.contingency(a,b[:-1])


def test_empty_confirmations_and_negative_start_age_are_not_hidden():
    r=row(100.,False);r['image_age_at_start_s']=-.1
    result=REPORT.summary([r],0.)
    assert result['max_confirmation_gap_s']==310.
    assert result['first_confirmation_offset_s'] is None
    assert result['negative_start_age_frames']==1
    assert result['estimated_end_to_end_p95_ms']==-50.
