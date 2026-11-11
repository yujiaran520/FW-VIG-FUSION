import math

import numpy as np
import pytest

from fw_vps.kernel import (KernelOptions,kernel_transform,
                            rotation_methods,transform_points,wrap_angle)
from fw_vps.alignment import AlignmentStrategy,AlignmentOptions,cache_matcher
from fw_vps.matching import ClassicalMatcher,Options


def strategy(**kwargs):
    return AlignmentStrategy(cache_matcher(ClassicalMatcher(Options()),'synthetic'),
        np.zeros((640,640),np.uint8),KernelOptions(**kwargs),AlignmentOptions())


def test_kernel_warp_round_trip_preserves_reference_pixel_centres():
    T=kernel_transform([500.,600.],math.radians(73),300,612,512)
    points=np.array([[0.,0.],[611.,511.],[306.,256.]])
    assert transform_points(transform_points(points,T),np.linalg.inv(T))==pytest.approx(points)
    assert transform_points([[(612-1)/2,(512-1)/2]],T)[0]==pytest.approx([500.,600.])


def rotation_model(angle):
    theta=math.radians(angle);c,s=math.cos(theta),math.sin(theta)
    H=np.array([[c,-s,300.],[s,c,400.],[0.,0.,1.]])
    points=np.float64([[x,y] for x in (5,30,65,95) for y in (5,30,65,95)])
    return dict(H=H,source=points,target=transform_points(points,H))


@pytest.mark.parametrize('angle',[-179.,-70.,45.,179.])
def test_three_rotation_methods_handle_wrapping_and_rectangle_ambiguity(angle):
    model=rotation_model(angle)
    methods=rotation_methods(model['H'],model['source'],model['target'],(100,100),(50,50))
    assert abs(wrap_angle(methods['fused']-math.radians(angle)))<math.radians(.01)
    assert 'keypoints' in methods


def test_first_rotation_is_not_artificially_clamped_to_zero():
    k=strategy()
    angle,_,error=k._rotation(rotation_model(179),(100,100),(50,50))
    assert error is None
    k.history.append(angle)
    _,_,error=k._rotation(rotation_model(-179),(100,100),(50,50))
    assert error is None
    _,_,error=k._rotation(rotation_model(90),(100,100),(50,50))
    assert error=='rotation_jump_rejected'


def test_only_published_outcome_can_commit_kernel_state():
    k=strategy();k.pending={'epoch':1.,'point':[100.,200.],'angle':1.,'fill':0.}
    k.observe_outcome({'result':'awaiting_confirmation'},1.)
    assert k.anchor is None
    k.observe_outcome({'result':'too_few_inliers'},1.)
    assert k.anchor is None
    k.observe_outcome({'result':'accepted_ground_point','kernel_size_px':300},1.)
    assert k.anchor==pytest.approx([100.,200.]);assert k.angle==pytest.approx(1.)


def test_weak_map_center_hypothesis_is_not_a_position_seed():
    k=strategy()
    assert k.anchor is None and k.anchor_epoch is None
    for _ in range(10):
        k.observe_outcome({'result':'too_few_inliers','kernel_used':True,'kernel_provisional':True},1.)
    assert k.anchor is None
    assert k.active_size==k.options.kernel_size_px

