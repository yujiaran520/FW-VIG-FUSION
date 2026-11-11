import cv2
import numpy as np
import pytest

from fw_vps.matching import ClassicalMatcher, Features, Options, geometry_check


POINTS = np.float64([[5,5],[50,5],[95,5],[95,50],[95,95],[50,95],[5,95],[5,50]])


def check(H, points=POINTS, options=None):
    target = cv2.perspectiveTransform(points.reshape(1,-1,2), H)[0]
    return geometry_check(H, points, target, (100,100), [50,50], options or Options())


def test_valid_rotation_translation_and_scale():
    H = np.array([[0.,-.45,500.],[.45,0.,300.],[0.,0.,1.]])
    error, details = check(H, options=Options(expected_scale=.446))
    assert error is None
    assert details['native_pixel_scale'] == pytest.approx(.45)
    assert details['ref_centre'] == pytest.approx([477.5,322.5])


@pytest.mark.parametrize('H,reason', [
    (np.diag([-1.,1.,1.]), 'reflected_or_collapsed_footprint'),
    (np.array([[1.,0.,0.],[0.,1.,0.],[.01,0.,-.2]]), 'projective_horizon'),
    (np.diag([1.,.1,1.]), 'degenerate_jacobian'),
    (np.diag([10.,10.,1.]), 'implausible_scale')])
def test_unsafe_homographies_rejected(H, reason):
    assert check(H, options=Options(expected_scale=.446))[0] == reason


def test_clustered_correspondences_do_not_count_as_position_support():
    points = POINTS*.1
    assert check(np.eye(3),points)[0] == 'clustered_inliers'


def test_resize_uses_pixel_centres_and_actual_rounded_dimensions():
    matcher = ClassicalMatcher(Options(query_scale=.5))
    class FakeDetector:
        def detectAndCompute(self,image,mask):
            return [cv2.KeyPoint(10.,20.,1.)], np.ones((1,61),dtype=np.uint8)
    matcher.detector = FakeDetector()
    f = matcher.extract(np.zeros((101,203),dtype=np.uint8),query=True)
    assert f.points[0] == pytest.approx([(10+.5)*203/102-.5,(20+.5)*101/50-.5])


def test_duplicate_reference_matches_are_not_independent_inliers():
    matcher = ClassicalMatcher(Options(min_inliers=8))
    points = np.float64([[i,i] for i in range(10)])
    features = Features(points,np.ones((10,61),dtype=np.uint8),(100,100))
    matcher.reference = features
    class FakeMatcher:
        def knnMatch(self,desc,k):
            return [[cv2.DMatch(i,0,1.),cv2.DMatch(i,1,10.)] for i in range(10)]
    matcher.global_matcher = FakeMatcher()
    result = matcher._estimate(features,np.arange(10),.8)
    assert result['matches'] == 1
    assert result['result'] == 'too_few_matches'


def test_invalid_options_fail_before_processing():
    for kwargs in ({'query_scale':0.}, {'min_inliers':4}, {'ratio_threshold':1.}, {'akaze_threshold':float('nan')}):
        with pytest.raises(ValueError): ClassicalMatcher(Options(**kwargs))


def test_eight_inliers_are_never_accepted_below_the_quality_gate():
    matcher = ClassicalMatcher(Options(expected_scale=1.0))
    features = Features(POINTS, np.ones((8,61),dtype=np.uint8), (100,100))
    matcher.reference = Features(np.tile(POINTS,(5,1)), np.ones((40,61),dtype=np.uint8),(100,100))
    matcher.extract = lambda image,query=False: features
    def estimate(query, indices, ratio):
        return {'H':np.eye(3),'source':POINTS,'target':POINTS,'matches':8,'inliers':8,'inlier_ratio':1.0}
    matcher._estimate = estimate
    result = matcher.match(np.zeros((100,100),dtype=np.uint8))
    assert result['inliers'] == 8
    assert result['result'] == 'too_few_inliers'
