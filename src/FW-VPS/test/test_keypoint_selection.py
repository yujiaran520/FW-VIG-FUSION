"""Deterministic score-preserving spatial selection; no model or map access."""
from dataclasses import replace

import numpy as np
import pytest

from fw_vps.alignment import CachedOnnxMatcher, FeatureCache
from fw_vps.matching import Options
from fw_vps.onnx_matching import OnnxMatcher, OnnxOptions, OnnxRunner, grid_keypoint_indices


def cluster():
    points = np.array([[10.+i*.01,10.] for i in range(100)]+
        [[60.+i*.01,10.] for i in range(5)]+
        [[10.+i*.01,60.] for i in range(5)]+
        [[60.+i*.01,60.] for i in range(5)],dtype=np.float32)
    scores = np.linspace(1.,.1,len(points),dtype=np.float32)
    return points,scores


def cells(points):
    return (points[:,1]>=50).astype(int)*2+(points[:,0]>=50).astype(int)


def test_grid_retains_spatial_support_instead_of_only_top_cluster():
    points,scores=cluster();original=points.copy()
    selected=grid_keypoint_indices(points,scores,(100,100),16,2,2)
    assert np.bincount(cells(points[selected]),minlength=4).tolist()==[4,4,4,4]
    assert np.max(selected)>99 and len(set(selected))==16
    assert np.all(np.diff(selected)>0) and np.array_equal(points,original)


def test_partial_round_uses_score_not_top_left_bias():
    points=np.array([[60,60],[61,60],[60,10],[61,10],[10,60],[11,60],[10,10],[11,10]])
    scores=np.arange(8,0,-1)/8
    selected=grid_keypoint_indices(points,scores,(100,100),6,2,2)
    assert selected.tolist()==[0,1,2,3,4,6]


def test_sparse_cells_donate_capacity_and_sparse_frames_never_pad_points():
    points,scores=cluster()
    selected=grid_keypoint_indices(points,scores,(100,100),40,2,2)
    assert len(selected)==40 and len(set(selected))==40
    assert np.bincount(cells(points[selected]),minlength=4).tolist()==[25,5,5,5]
    assert grid_keypoint_indices(points[:3],scores[:3],(100,100),512).tolist()==[0,1,2]
    assert not len(grid_keypoint_indices(np.empty((0,2)),np.empty(0),(100,100),512))


def test_selection_is_deterministic_with_ties_and_unsigned_scores():
    points,scores=cluster();scores[:]=1
    a=grid_keypoint_indices(points,scores,(100,100),17,2,2)
    np.testing.assert_array_equal(a,grid_keypoint_indices(points,scores,(100,100),17,2,2))
    assert len(grid_keypoint_indices(points,np.arange(len(points),dtype=np.uint8),(100,100),17,2,2))==17


@pytest.mark.parametrize('points,scores,shape,budget,rows,cols',[
    ([[100.,0.]],[.9],(100,100),20,2,2),([[-1.,0.]],[.9],(100,100),20,2,2),
    ([[1.,2.]],[float('nan')],(100,100),20,2,2),([[1.,2.]],[.9],(100,100),0,2,2),
    ([[1.,2.]],[.9],(100,100),20,0,2),([[1.,2.]],[.9],(100,100),20,2,33),
    ([[1.,2.]],[.9,.8],(100,100),20,2,2)])
def test_invalid_selection_inputs_rejected(points,scores,shape,budget,rows,cols):
    with pytest.raises(ValueError):
        grid_keypoint_indices(points,scores,shape,budget,rows,cols)


class Runner:
    calls=0
    def extract(self,image):
        self.calls+=1
        p,s=cluster();d=np.zeros((len(p),256),np.float32);d[:,0]=np.arange(len(p))
        return p,s,d


def test_descriptor_indices_follow_the_selected_real_points():
    runner=Runner()
    opts=OnnxOptions(onnx_keypoint_selection='grid',onnx_max_keypoints=20,onnx_grid_rows=2,onnx_grid_cols=2)
    m=OnnxMatcher(Options(),opts,runner)
    features=m.extract(np.zeros((100,100),np.uint8),query=True)
    indices=features.descriptors[:,0].astype(int);p,_=cluster()
    np.testing.assert_allclose(features.points,p[indices])
    assert len(features.points)==20 and indices.max()>99


def test_score_default_retains_the_original_output_order():
    m=OnnxMatcher(Options(),OnnxOptions(),Runner())
    f=m.extract(np.zeros((100,100),np.uint8));p,_=cluster()
    np.testing.assert_array_equal(f.points,p)
    np.testing.assert_array_equal(f.descriptors[:,0],np.arange(len(p)))


def test_exact_cache_invalidates_on_selection_budget_pool_and_grid():
    runner=Runner();runner.calls=0
    m=CachedOnnxMatcher(Options(),OnnxOptions(),runner,FeatureCache('m'),FeatureCache('q',2))
    image=np.zeros((100,100),np.uint8)
    m.extract(image);m.extract(image);assert runner.calls==1
    m.onnx_options=replace(m.onnx_options,onnx_keypoint_selection='grid',onnx_max_keypoints=20)
    assert len(m.extract(image).points)==20 and runner.calls==2
    m.onnx_options=replace(m.onnx_options,onnx_grid_rows=5);m.extract(image);assert runner.calls==3
    m.onnx_options=replace(m.onnx_options,onnx_selection_pool_size=1536);m.extract(image);assert runner.calls==4


@pytest.mark.parametrize('selection,budget,expected',[('score',768,768),('grid',768,1024),('grid',512,1024)])
def test_native_extraction_sees_frozen_pool_before_grid_selection(selection,budget,expected):
    class Library:
        capacity=None
        def fw_vps_onnx_extract(self,handle,image,h,w,n,*args):
            self.capacity=n
            return 0
        def fw_vps_onnx_destroy(self,handle):
            pass
    r=OnnxRunner.__new__(OnnxRunner)
    r.options=OnnxOptions(onnx_keypoint_selection=selection,onnx_max_keypoints=budget)
    r.lib=Library();r.handle=1
    p,_,_=r.extract(np.zeros((32,32),np.float32))
    assert r.lib.capacity==expected and len(p)==0
    r.close()


def test_invalid_grid_configuration_fails_before_gpu_loading(tmp_path):
    path=tmp_path/'model.onnx';path.touch()
    base=OnnxOptions(onnx_superpoint_path=str(path),onnx_lightglue_path=str(path))
    for changes in (dict(onnx_keypoint_selection='random'),dict(onnx_grid_rows=0),
        dict(onnx_grid_cols=33),dict(onnx_selection_pool_size=512,onnx_keypoint_selection='grid'),
        dict(onnx_grid_rows=6.5)):
        with pytest.raises(ValueError):replace(base,**changes).validate()
