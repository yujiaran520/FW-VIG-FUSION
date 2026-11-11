"""Live-node glue: fake network only, real map/header/confirmation/publication path."""
import numpy as np
import pytest
import rclpy
from cv_bridge import CvBridge
from osgeo import gdal, osr

from fw_vps.fw_vps_node import FwVpsNode
from fw_vps.matching import Features


@pytest.mark.parametrize('backend',['onnx','classical'])
@pytest.mark.parametrize('reference_guard',['before_match','during_match','expiry_during_match'])
def test_both_default_backends_share_alignment_confirmation_and_replay_reset(tmp_path, monkeypatch,backend,reference_guard):
    class Runner:
        def __init__(self, options):
            pass
        def extract(self, image):
            points=np.array([[x,y] for x in range(20,600,80) for y in range(20,600,80)],np.float32)
            return points,np.ones(len(points)),np.zeros((len(points),256),np.float32)
    monkeypatch.setattr('fw_vps.onnx_matching.OnnxRunner',Runner)
    def classical_features(self,gray,query=False):
        points=np.array([[x,y] for x in range(20,600,80) for y in range(20,600,80)],np.float64)
        return Features(points,np.zeros((len(points),61),np.uint8),gray.shape)
    monkeypatch.setattr('fw_vps.matching.ClassicalMatcher.extract',classical_features)
    path=tmp_path/'synthetic.tif'
    image=np.zeros((640,640),np.uint8)
    ds=gdal.GetDriverByName('GTiff').Create(str(path),640,640,1,gdal.GDT_Byte)
    crs=osr.SpatialReference();crs.ImportFromEPSG(32635)
    ds.SetProjection(crs.ExportToWkt());ds.SetGeoTransform((360000,.5,0,6670000,0,-.5))
    ds.GetRasterBand(1).WriteArray(image);ds.FlushCache();ds=None
    model=tmp_path/'fake.onnx';model.write_bytes(b'test contract; never executed')
    rclpy.init(args=['--ros-args','-p',f'ref_tile_path:={path}','-p',f'matching_backend:={backend}',
                    '-p','confirmation_frames:=2','-p','roi_size:=0',
                    '-p',f'onnx_superpoint_path:={model}','-p',f'onnx_lightglue_path:={model}'])
    node=None
    try:
        node=FwVpsNode()
        fixes=[];outcomes=[]
        node._publish=lambda x,y,stamp:fixes.append((stamp.sec,stamp.nanosec))
        node.match_observer=lambda image,probe,details,trace:outcomes.append(details['result'])
        state={'result':'accepted_ground_point','angle':0.}
        def match(image,epoch,probe):
            node.alignment.pending=dict(epoch=epoch,point=[300.,300.],angle=0.,fill=0.)
            return dict(result=state['result'],ref_centre=[300.,300.],kernel_size_px=300,
                        inliers=25,inlier_ratio=.8,search_mode='synthetic',
                        rotation_methods_deg={'fused':state['angle']})
        node.alignment.match=match
        def send(sec):
            msg=CvBridge().cv2_to_imgmsg(image,encoding='mono8')
            msg.header.stamp.sec=sec;msg.header.stamp.nanosec=123456789
            node._image_cb(msg);node._match_cb()
        send(42)
        assert outcomes[-1]=='awaiting_confirmation' and node.alignment.anchor is None
        send(42)
        assert len(outcomes)==1 and not fixes
        send(43)
        assert fixes==[(43,123456789)] and node.alignment.anchor is not None
        state['result']='too_few_inliers';send(44)
        state['result']='accepted_ground_point';send(45)
        assert outcomes[-1]=='awaiting_confirmation' and len(fixes)==1
        state['angle']=90.;send(46)
        assert outcomes[-1]=='confirmation_rotation_jump_rejected' and len(fixes)==1
        state['angle']=0.;send(40)
        assert outcomes[-1]=='awaiting_confirmation' and node.alignment.anchor is None
        send(41)
        assert fixes[-1]==(41,123456789) and len(fixes)==2
        def invalidate_reference():
            if reference_guard=='expiry_during_match':
                def expired(filename):raise ValueError('Mapbox cache expired; synthetic regression only')
                monkeypatch.setattr('fw_vps.fw_vps_node.validate_local_map',expired)
            else:
                with path.open('ab') as stream:stream.write(b'\0')
        if reference_guard=='before_match':invalidate_reference()
        else:
            def invalidating_match(image,epoch,probe):
                result=match(image,epoch,probe)
                invalidate_reference()
                return result
            node.alignment.match=invalidating_match
        reason='cache expired' if reference_guard=='expiry_during_match' else 'Reference map changed'
        with pytest.raises(ValueError,match=reason):send(44)
        assert len(fixes)==2
    finally:
        if node is not None:node.destroy_node()
        rclpy.shutdown()
