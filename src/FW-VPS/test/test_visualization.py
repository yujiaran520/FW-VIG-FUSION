import json

import numpy as np
import pytest

from fw_vps.matching import ClassicalMatcher,Options
from fw_vps.visualization import MatchView,status_color


def test_published_pending_and_rejected_are_visually_distinct():
    assert len({status_color(result) for result in
                ('accepted_ground_point','awaiting_confirmation','too_few_inliers')}) == 3
    view=MatchView(np.zeros((600,700,3),dtype=np.uint8),100.)
    image=np.zeros((512,612),dtype=np.uint8)
    for result in ('too_few_inliers','awaiting_confirmation','accepted_ground_point'):
        view.update(image,(306,256),{'result':result,'ref_centre':[350.,300.],'stamp':150.},None)
        rendered=view.render()
        assert rendered.shape==(800,1640,3)
    assert len(view.history)==1
    view.frozen=True
    view.update(image,(306,256),{'result':'too_few_inliers'},None)
    assert view.details['result']=='accepted_ground_point'
    assert len(view.history)==1


def test_opt_in_trace_does_not_change_matching_result_or_leak_arrays_into_json():
    rng=np.random.default_rng(17)
    image=rng.integers(0,256,(640,640),dtype=np.uint8)
    matcher=ClassicalMatcher(Options(min_inliers=12))
    matcher.prepare(image)
    query=image[128:512,128:512]
    first=matcher.match(query)
    assert matcher.last_debug is None
    matcher.capture_debug=True
    second=matcher.match(query)
    assert first['result']==second['result']=='accepted_ground_point'
    assert first['inliers']==second['inliers']
    assert first['ref_centre']==pytest.approx(second['ref_centre'])
    assert '_candidate_source' in matcher.last_debug
    assert not any(key.startswith('_') for key in second)
    json.dumps(second)


def test_view_renders_the_actual_normalized_kernel_not_a_different_native_crop():
    view=MatchView(np.zeros((600,700,3),np.uint8),100.)
    details={'result':'low_inlier_ratio','search_strategy':'orientation_scale_cache','kernel_used':True,
             'kernel_polygon':[[100.,100.],[400.,100.],[400.,350.],[100.,350.]],'kernel_size_px':300}
    trace={'_candidate_source':np.array([[10.,10.],[50.,50.]]),
           '_candidate_target':np.array([[200.,200.],[250.,250.]]),'_inlier_mask':np.array([True,False]),
           '_display_reference_image':np.full((512,612),190,np.uint8),
           '_display_candidate_target':np.array([[10.,10.],[50.,50.]])}
    view.update(np.zeros((512,612),np.uint8),(306,256),details,trace)
    canvas=view.render()
    assert canvas[400,850].tolist()==[190,190,190]
    assert not view.history


def test_fusion_view_renders_independent_odometry_and_alignment_status():
    view=MatchView(np.zeros((600,700,3),np.uint8),100.)
    view.fusion_enabled=True
    view.fusion_status.update(raw_count=100,alignment='locked',body_count=12,fused_count=40)
    view.pipeline_label='0.5x left replay | CPU AKAZE | CUDA undistortion'
    assert view.render().shape==(800,1640,3)
    assert not view.history


@pytest.mark.parametrize('backend,detector,hamming,descriptor,matcher',[
    ('onnx','akaze','cpu','SuperPoint（256维）','LightGlue／ORT CUDA'),
    ('classical','akaze','cuda','AKAZE-MLDB（二进制）','CUDA Hamming'),
    ('classical','rootsift','cpu','RootSIFT（128维）','CPU FLANN／L2')])
def test_actual_descriptor_and_matcher_are_separate_and_included_in_render(backend,detector,hamming,descriptor,matcher):
    view=MatchView(np.zeros((600,700,3),np.uint8),100.)
    view.set_matcher_labels(backend,detector,hamming)
    texts=[];view.text=lambda canvas,text,*args,**kwargs:texts.append(text)
    assert view.render().shape==(800,1640,3)
    assert any(f'描述子：{descriptor}｜匹配器：{matcher}'==text for text in texts)


def test_independent_view_counts_attempts_without_a_fusion_monitor():
    view=MatchView(np.zeros((600,700,3),np.uint8),100.)
    for result in ('too_few_matches','awaiting_confirmation','accepted_ground_point'):
        view.update(np.zeros((512,612),np.uint8),(306,256),dict(result=result,ref_centre=[350.,300.]),None)
    assert view.overlay['attempts']==3 and len(view.history)==1
