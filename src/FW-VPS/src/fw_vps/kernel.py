"""Image-kernel geometry used only by the shared orientation/scale alignment.

This helper has no search/fallback entry point. Only confirmed fixes commit state.
"""
from collections import deque
from dataclasses import dataclass, replace
import math

import cv2
import numpy as np

from fw_vps.matching import geometry_check


def wrap_angle(angle):
    return (float(angle)+math.pi)%(2*math.pi)-math.pi


def circular_median(angles):
    angles=np.asarray(angles,dtype=float)
    centre=math.atan2(float(np.sin(angles).sum()),float(np.cos(angles).sum()))
    return wrap_angle(centre+float(np.median([wrap_angle(a-centre) for a in angles])))


def transform_points(points,T):
    points=np.asarray(points,dtype=np.float64).reshape(-1,2)
    if not len(points):return points
    homogeneous=np.column_stack([points,np.ones(len(points))])@T.T
    return homogeneous[:,:2]/homogeneous[:,2,None]


def kernel_transform(centre,angle,size,out_width,out_height):
    """Kernel pixel centres -> native reference pixel centres; invert once for warp."""
    c,s=math.cos(angle),math.sin(angle)
    A=(size/out_width)*np.array([[c,-s],[s,c]])
    T=np.eye(3)
    T[:2,:2]=A
    T[:2,2]=np.asarray(centre)-A@[(out_width-1)/2.,(out_height-1)/2.]
    return T


def rotation_methods(H,source,target,shape,probe):
    """Homography polar rotation, long keypoint-pair median, rectangle tilt modulo90deg."""
    p=np.array([*probe,1.]);q=H@p;q=q[:2]/q[2]
    J=(H[:2,:2]-q[:,None]*H[2,:2])/(H[2]@p)
    u,_,vt=np.linalg.svd(J);rotation=u@vt
    hom=math.atan2(rotation[1,0],rotation[0,0])
    methods={'homography':hom}
    source,target=np.asarray(source),np.asarray(target)
    # Deterministic bounded pair sampling; only long baselines from verified inliers.
    indices=np.linspace(0,len(source)-1,min(len(source),32)).astype(int)
    pairs=[]
    for i in range(len(indices)):
        for j in range(i+1,len(indices)):
            a=source[indices[j]]-source[indices[i]];b=target[indices[j]]-target[indices[i]]
            if np.linalg.norm(a)<.15*math.hypot(*shape) or np.linalg.norm(b)<2:continue
            pairs.append(math.atan2(a[0]*b[1]-a[1]*b[0],float(a@b)))
    if pairs:methods['keypoints']=circular_median(pairs)
    h,w=shape
    polygon=transform_points([[0,0],[w-1,0],[w-1,h-1],[0,h-1]],H).astype(np.float32)
    _,(rw,rh),tilt=cv2.minAreaRect(polygon)
    if min(rw,rh)>1 and max(rw,rh)/min(rw,rh)>1.05:
        rect=math.radians(tilt)
        # Rectangle orientation has a90deg ambiguity. Resolve it against H, not against zero.
        methods['contour']=min((rect+k*math.pi/2 for k in range(-4,5)),key=lambda a:abs(wrap_angle(a-hom)))
    methods['fused']=circular_median(list(methods.values()))
    return methods


@dataclass
class KernelOptions:
    kernel_size_px: int=300
    kernel_max_size_px: int=900
    kernel_grow_fill_ratio: float=.85
    kernel_grow_factor: float=1.25
    kernel_failure_growth_interval: int=2
    kernel_output_width: int=0
    kernel_rotation_history: int=10
    kernel_max_rotation_change_deg: float=30.
    kernel_rotation_std_deg: float=15.
    kernel_reset_failures: int=5
    kernel_timeout_s: float=5.

    def validate(self):
        if not all(math.isfinite(v) for v in vars(self).values() if isinstance(v,(int,float))):raise ValueError('Nonfinite kernel option')
        if (self.kernel_size_px<32 or self.kernel_max_size_px<self.kernel_size_px or
                not 0<self.kernel_grow_fill_ratio<=1 or self.kernel_grow_factor<=1 or
                self.kernel_failure_growth_interval<1 or self.kernel_output_width!=0 and self.kernel_output_width<32 or
                self.kernel_rotation_history<1 or not 0<self.kernel_max_rotation_change_deg<=180 or
                not 0<self.kernel_rotation_std_deg<=180 or self.kernel_reset_failures<1 or self.kernel_timeout_s<=0):
            raise ValueError('Invalid kernel options')


class ImageKernel:
    def __init__(self,base,reference_gray,options):
        options.validate()
        self.base,self.gray,self.options=base,reference_gray,options
        self.base.capture_model=True
        self.local=base.spawn_local(replace(base.options,query_scale=1.,expected_scale=0.))
        self.local.capture_model=True
        self.reset()

    def reset(self):
        self.anchor=None
        self.anchor_epoch=None
        self.angle=0.
        self.history=deque(maxlen=self.options.kernel_rotation_history)
        self.active_size=self.options.kernel_size_px
        self.failures=0
        self.pending=None

    def _rotation(self,model,shape,probe):
        methods=rotation_methods(model['H'],model['source'],model['target'],shape,probe)
        angle=methods['fused']
        if self.history:
            if abs(wrap_angle(angle-self.history[-1]))>math.radians(self.options.kernel_max_rotation_change_deg):
                return None,methods,'rotation_jump_rejected'
            recent=np.unwrap(np.array([*list(self.history)[-2:],angle]))
            if len(recent)>=3 and np.std(recent)>math.radians(self.options.kernel_rotation_std_deg):
                return None,methods,'rotation_variance_rejected'
        return angle,methods,None

    def _match_kernel(self,image,probe,centre,angle,size):
        """One actual image kernel, with all final checks in native map pixels."""
        h,w=image.shape
        ow=self.options.kernel_output_width or w;oh=max(8,round(h*ow/w))
        T=kernel_transform(centre,angle,size,ow,oh)
        polygon=transform_points([[0,0],[ow-1,0],[ow-1,oh-1],[0,oh-1]],T)
        meta=dict(kernel_center=np.asarray(centre).tolist(),kernel_polygon=polygon.tolist(),
                  kernel_size_px=size,kernel_angle_deg=math.degrees(angle))
        gh,gw=self.gray.shape
        if np.any(polygon<0) or np.any(polygon[:,0]>=gw) or np.any(polygon[:,1]>=gh):
            return dict(meta,result='kernel_outside_map')
        kernel=cv2.warpPerspective(self.gray,np.linalg.inv(T),(ow,oh),
                     flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
        self.local.options=replace(self.base.options,query_scale=1.,expected_scale=self.base.options.expected_scale/(size/ow))
        self.local.capture_debug=self.base.capture_debug
        self.base.last_model=self.base.last_debug=None
        try:self.local.prepare(kernel)
        except ValueError:return dict(meta,result='too_few_kernel_features')
        result=self.local.match(image,probe=probe)
        model=self.local.last_model
        if model is not None and 'H' in model:
            native=dict(model,H=T@model['H'],target=transform_points(model['target'],T))
            if self.base.capture_debug:
                native['_candidate_target']=transform_points(model.get('_candidate_target',[]),T)
                native['_display_reference_image']=kernel
                native['_display_candidate_target']=model.get('_candidate_target',np.empty((0,2)))
                native['_display_ref_centre']=result.get('ref_centre')
            self.base.last_model=native
            if self.base.capture_debug:self.base.last_debug=native
            if result['result']=='accepted_ground_point':
                error,geometry=geometry_check(native['H'],native['source'],native['target'],image.shape,probe,self.base.options)
                result.update(geometry)
                result['result']=error or 'accepted_ground_point'
            elif 'ref_centre' in result:
                result['ref_centre']=transform_points([result['ref_centre']],T)[0].tolist()
            if result['result']=='accepted_ground_point':
                corners=transform_points([[0,0],[w-1,0],[w-1,h-1],[0,h-1]],model['H'])
                (_, _),(rw,rh),_=cv2.minAreaRect(corners.astype(np.float32))
                result['kernel_footprint_fill']=float(rw*rh/(ow*oh))
        elif self.base.capture_debug and model is not None:
            native=dict(model)
            native['_display_reference_image']=kernel
            native['_display_candidate_target']=model.get('_candidate_target',np.empty((0,2)))
            native['_candidate_target']=transform_points(model.get('_candidate_target',[]),T)
            self.base.last_debug=native
        return dict(result,**meta,search_mode='rotated_resized_kernel')

    def observe_outcome(self,result,epoch):
        if result['result']=='accepted_ground_point' and self.pending is not None and self.pending['epoch']==epoch:
            point=np.array(self.pending['point'],dtype=float)
            self.anchor,self.anchor_epoch=point,epoch
            self.history.append(self.pending['angle'])
            weights=np.arange(1,len(self.history)+1,dtype=float)
            self.angle=math.atan2(float(weights@np.sin(self.history)),float(weights@np.cos(self.history)))
            self.failures=0
            if self.pending['fill']>=self.options.kernel_grow_fill_ratio:
                self.active_size=min(self.options.kernel_max_size_px,round(self.active_size*self.options.kernel_grow_factor))
        elif result['result']!='awaiting_confirmation':
            self.failures+=1
            if self.anchor is not None and result.get('kernel_used') and self.failures%self.options.kernel_failure_growth_interval==0:
                self.active_size=min(self.options.kernel_max_size_px,round(self.active_size*self.options.kernel_grow_factor))
