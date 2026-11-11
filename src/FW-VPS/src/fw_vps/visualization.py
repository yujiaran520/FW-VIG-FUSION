"""Pure image rendering for VPS inspection; never changes matching or publishes fixes."""
import cv2
import numpy as np
from fw_vps.chinese_text import draw


WINDOW_TITLE = 'FW-VPS实时定位：图像匹配与地图轨迹'

RESULTS={'waiting_for_left_image':'等待左图','accepted_ground_point':'已发布地表定位','awaiting_confirmation':'等待再次确认',
    'too_few_inliers':'独立内点不足','too_few_matches':'描述子匹配不足','low_inlier_ratio':'内点率不足',
    'no_features':'图像特征不足','too_few_reference_features':'地图特征不足','homography_failed':'单应估计失败',
    'position_jump_rejected':'位置跳变拒绝','kernel_outside_map':'搜索核超出地图','too_few_kernel_features':'核内特征不足',
    'rotation_jump_rejected':'旋转跳变拒绝','rotation_variance_rejected':'旋转不稳定','opencv_match_error':'匹配算子异常',
    'clustered_inliers':'内点过度集中','unsupported_center':'中心缺少内点支持','outside_reference':'定位超出地图',
    'ambiguous_search_candidates':'搜索候选存在空间歧义','search_budget_exhausted':'搜索预算已耗尽',
    'confirmation_rotation_jump_rejected':'连续曝光朝向不一致',
    'outside_matching_window':'起降／非巡航段：仅显示左图，不匹配','invalid_rotation':'朝向无效，拒绝确认'}


def draw_tracks(overview,tracks,scale,map_shape):
    colors={'vins':(255,185,30),'fused':(70,235,70)}
    outside={};h,w=map_shape
    for name,color in colors.items():
        rows=np.asarray(tracks.get(name,[]),dtype=float).reshape(-1,3)
        inside=np.isfinite(rows).all(axis=1)&(rows[:,1]>=0)&(rows[:,1]<w)&(rows[:,2]>=0)&(rows[:,2]<h)
        outside[name]=int((~inside).sum());previous=None
        for row,valid in zip(rows,inside):
            if not valid:previous=None;continue
            point=tuple(np.rint(row[1:]*scale).astype(int))
            if previous is not None and 0<row[0]-previous[0]<=2.:
                cv2.line(overview,previous[1],point,color,2,cv2.LINE_AA)
            previous=(row[0],point)
        if len(rows) and inside[-1]:cv2.circle(overview,tuple(np.rint(rows[-1,1:]*scale).astype(int)),4,color,-1)
    return outside


class X11WindowWatcher:
    """GTK3 OpenCV4.5 returns-1 for VISIBLE even when open; track its X11 client ID."""
    def __init__(self, title):
        import ctypes as ct
        from ctypes.util import find_library
        self.ct, self.title, self.window_id = ct, title.encode(), None
        self.lib = ct.CDLL(find_library('X11'))
        self.lib.XOpenDisplay.argtypes=[ct.c_char_p];self.lib.XOpenDisplay.restype=ct.c_void_p
        self.lib.XDefaultRootWindow.argtypes=[ct.c_void_p];self.lib.XDefaultRootWindow.restype=ct.c_ulong
        self.lib.XInternAtom.argtypes=[ct.c_void_p,ct.c_char_p,ct.c_int];self.lib.XInternAtom.restype=ct.c_ulong
        self.lib.XGetWindowProperty.argtypes=[ct.c_void_p,ct.c_ulong,ct.c_ulong,ct.c_long,ct.c_long,ct.c_int,ct.c_ulong,
            ct.POINTER(ct.c_ulong),ct.POINTER(ct.c_int),ct.POINTER(ct.c_ulong),ct.POINTER(ct.c_ulong),ct.POINTER(ct.POINTER(ct.c_ubyte))]
        self.lib.XFetchName.argtypes=[ct.c_void_p,ct.c_ulong,ct.POINTER(ct.c_char_p)]
        self.lib.XFree.argtypes=[ct.c_void_p]
        self.lib.XCloseDisplay.argtypes=[ct.c_void_p]
        self.display=self.lib.XOpenDisplay(None)
        if not self.display:raise RuntimeError('Cannot open X11 display for viewer window tracking')
        self.root=self.lib.XDefaultRootWindow(self.display)
        self.atom=self.lib.XInternAtom(self.display,b'_NET_CLIENT_LIST',0)
        self.name_atom=self.lib.XInternAtom(self.display,b'_NET_WM_NAME',0)

    def is_open(self):
        ct=self.ct
        actual=ct.c_ulong();fmt=ct.c_int();count=ct.c_ulong();remaining=ct.c_ulong();data=ct.POINTER(ct.c_ubyte)()
        status=self.lib.XGetWindowProperty(self.display,self.root,self.atom,0,4096,0,0,
            ct.byref(actual),ct.byref(fmt),ct.byref(count),ct.byref(remaining),ct.byref(data))
        ids=[]
        if status==0 and fmt.value==32 and data:
            ids=list(ct.cast(data,ct.POINTER(ct.c_ulong))[:count.value])
        if data:self.lib.XFree(data)
        if self.window_id is not None:return self.window_id in ids
        for window in ids:
            utf8=self.ct.POINTER(self.ct.c_ubyte)();n=self.ct.c_ulong();rest=self.ct.c_ulong();typ=self.ct.c_ulong();kind=self.ct.c_int()
            self.lib.XGetWindowProperty(self.display,window,self.name_atom,0,4096,0,0,
                self.ct.byref(typ),self.ct.byref(kind),self.ct.byref(n),self.ct.byref(rest),self.ct.byref(utf8))
            matches=bool(utf8 and kind.value==8 and self.ct.string_at(utf8,n.value)==self.title)
            if utf8:self.lib.XFree(utf8)
            if matches:self.window_id=window;break
            name=ct.c_char_p()
            found=self.lib.XFetchName(self.display,window,ct.byref(name))
            matches=bool(found and name.value==self.title)
            if name:self.lib.XFree(name)
            if matches:self.window_id=window;break
        # Allow asynchronous window-manager registration during initial startup.
        return True

    def close(self):
        if self.display:self.lib.XCloseDisplay(self.display);self.display=None


def status_color(result):
    if result == 'accepted_ground_point': return (40, 220, 40)
    if result == 'awaiting_confirmation': return (0, 190, 255)
    return (60, 60, 245)


class MatchView:
    width, height = 1640, 800

    def __init__(self, reference_bgr, origin_s, start_s=40.):
        self.reference = reference_bgr
        self.origin_s = origin_s
        self.start_s = start_s
        self.history = []
        self.show_all = False
        self.frozen = False
        self.playback = '启动中'
        self.pipeline_label = '左图1.0倍回放｜AKAZE特征｜CUDA去畸变'
        self.descriptor_label = 'AKAZE-MLDB（二进制）'
        self.matcher_label = 'CPU Hamming'
        self.fusion_enabled = False
        self.fusion_status = {'alignment':'waiting','raw_count':0,'body_count':0,'fused_count':0}
        self.footer_label = '首次有效定位后自动暂停；空格继续回放。'
        self.header_label = ''
        self.details = {'result': 'waiting_for_left_image'}
        self.image = None
        self.probe = None
        self.trace = None
        self.canvas = None
        self.overlay = {}
        self.render_ms = 0.
        self.gates_label = '质量门槛：20个独立内点、30%内点率＋几何校验＋两次确认'
        # Cache the immutable overview instead of resampling the satellite on every redraw.
        mh,mw=self.reference.shape[:2];self.overview_scale=min(425/mw,380/mh)
        self.overview_base=cv2.resize(self.reference,(round(mw*self.overview_scale),round(mh*self.overview_scale)))

    def update(self, image, probe, details, trace):
        if not self.fusion_enabled:
            self.overlay['attempts']=self.overlay.get('attempts',0)+1
        if details['result'] == 'accepted_ground_point': self.history.append(tuple(details['ref_centre']))
        if self.frozen: return
        self.image, self.probe = image.copy(), tuple(probe)
        self.details, self.trace = dict(details), trace

    def set_matcher_labels(self, backend, detector='akaze', hamming_backend='cpu'):
        if backend=='onnx':
            self.descriptor_label='SuperPoint（256维）'
            self.matcher_label='LightGlue／ORT CUDA'
        elif backend=='classical' and detector=='akaze':
            self.descriptor_label='AKAZE-MLDB（二进制）'
            self.matcher_label=f'{hamming_backend.upper()} Hamming'
        elif backend=='classical' and detector=='rootsift':
            self.descriptor_label='RootSIFT（128维）'
            self.matcher_label='CPU FLANN／L2'
        else:raise ValueError('Unknown visual descriptor/backend')

    @staticmethod
    def text(canvas, text, point, color=(225, 225, 225), scale=.6):
        draw(canvas,text,point,color,scale)

    def render(self):
        import time
        started=time.perf_counter()
        out = np.full((self.height, self.width, 3), 24, np.uint8)
        details, trace = self.details, self.trace or {}
        result = details['result']
        color = status_color(result)
        mode='FW-VIG-FUSION联合定位' if self.fusion_enabled else 'FW-VPS独立匹配'
        tail='只显示定位输出，不加载真值' if self.fusion_enabled else '不启动FW-VINS或FW-UKF'
        self.text(out, self.header_label or f'{mode}｜{self.pipeline_label}｜{tail}', (15, 27), scale=.60)
        suffix=RESULTS.get(result,'未定位：未通过安全校验')
        self.text(out, f'{self.playback}｜{suffix}', (15, 58), color, .72)
        self.text(out,f'描述子：{self.descriptor_label}｜匹配器：{self.matcher_label}',(610,58),scale=.53)
        offset = details.get('stamp', self.origin_s)-self.origin_s
        self.text(out, f'匹配图时刻 {offset:.2f}秒｜候选对应 {details.get("matches",0)}｜独立内点 {details.get("inliers",0)} '
            f'（{100*details.get("inlier_ratio",0):.1f}%）｜计算 {details.get("processing_ms",0):.1f}毫秒｜本帧假设 {len(details.get("alignment_attempts",[]))}', (15, 88))
        self.text(out, '共享去畸变左图（当前匹配的原采集时刻）', (15, 117), scale=.56)
        displayed_reference=trace.get('_display_reference_image')
        self.text(out, '实际旋转／重采样的匹配核' if displayed_reference is not None else
                  '地图候选区域（不是定位真值）', (645, 117), scale=.52)
        self.text(out, '地图轨迹对照（仅已到达的时刻）', (1180, 117), scale=.52)
        map_height, map_width = self.reference.shape[:2]
        map_x, map_y, panel_y = 642, 130, 130
        candidate = details.get('ref_centre')
        if candidate is None and 'H' in trace and self.probe is not None:
            p = np.array([*self.probe, 1.]) @ trace['H'].T
            if np.isfinite(p).all() and abs(p[2]) > 1e-9:
                point = p[:2]/p[2]
                if np.isfinite(point).all(): candidate = point.tolist()
        targets = trace.get('_candidate_target', np.empty((0, 2)))
        # A rejected model is allowed a red candidate marker, never a green position.
        if candidate is not None and (not np.isfinite(candidate).all() or not 0 <= candidate[0] < map_width or not 0 <= candidate[1] < map_height):
            candidate = None
        focus = candidate if candidate is not None else (np.median(targets, axis=0) if len(targets) else [map_width/2,map_height/2])
        crop_w, crop_h = min(512,map_width), min(512,map_height)
        x0 = int(np.clip(round(focus[0])-crop_w//2, 0, map_width-crop_w))
        y0 = int(np.clip(round(focus[1])-crop_h//2, 0, map_height-crop_h))
        patch = self.reference[y0:y0+crop_h,x0:x0+crop_w] if displayed_reference is None else displayed_reference
        if patch.ndim==2:patch=cv2.cvtColor(patch,cv2.COLOR_GRAY2BGR)
        display_h,display_w=patch.shape[:2]
        map_scale = min(512/display_w,512/display_h)
        view_patch = cv2.resize(patch,(round(display_w*map_scale),round(display_h*map_scale)))
        out[map_y:map_y+view_patch.shape[0],map_x:map_x+view_patch.shape[1]] = view_patch
        if self.image is not None:
            ih, iw = self.image.shape
            scale = min(612/iw,512/ih)
            resized = cv2.resize(self.image,(round(iw*scale),round(ih*scale)))
            out[panel_y:panel_y+resized.shape[0],15:15+resized.shape[1]] = cv2.cvtColor(resized,cv2.COLOR_GRAY2BGR)
            def left_point(point): return tuple(np.rint(np.array(point)*scale+[15,panel_y]).astype(int))
            display_origin=[x0,y0] if displayed_reference is None else [0,0]
            def right_point(point): return tuple(np.rint((np.array(point)-display_origin)*map_scale+[map_x,map_y]).astype(int))
            sources = trace.get('_candidate_source', np.empty((0,2)))
            line_targets=targets if displayed_reference is None else trace.get('_display_candidate_target',np.empty((0,2)))
            mask = trace.get('_inlier_mask',np.zeros(len(sources),dtype=bool))
            indices = np.arange(len(sources)) if self.show_all else np.flatnonzero(mask)
            # Bound rendering, not matching. All correspondence counts remain unmodified.
            if len(indices)>100: indices=indices[np.linspace(0,len(indices)-1,100).astype(int)]
            for i in indices:
                if i>=len(line_targets):continue
                b = line_targets[i]
                if not display_origin[0] <= b[0] < display_origin[0]+display_w or not display_origin[1] <= b[1] < display_origin[1]+display_h: continue
                a,b = left_point(sources[i]),right_point(b)
                line_color = color if mask[i] else (110,110,110)
                cv2.line(out,a,b,line_color,1,cv2.LINE_AA)
                cv2.circle(out,a,3,line_color,-1);cv2.circle(out,b,3,line_color,-1)
            cv2.drawMarker(out,left_point(self.probe),(255,255,255),cv2.MARKER_CROSS,20,2)
            display_candidate=candidate if displayed_reference is None else trace.get('_display_ref_centre')
            if display_candidate is not None: cv2.drawMarker(out,right_point(display_candidate),color,cv2.MARKER_CROSS,20,2)
        overview_scale=self.overview_scale
        overview=self.overview_base.copy()
        ox,oy=1180,130
        if details.get('kernel_used') and 'kernel_polygon' in details:
            cv2.polylines(overview,[np.rint(np.array(details['kernel_polygon'])*overview_scale).astype(np.int32)],True,(255,210,0),2)
        else:
            cv2.rectangle(overview,tuple(np.rint(np.array([x0,y0])*overview_scale).astype(int)),
                          tuple(np.rint(np.array([x0+crop_w,y0+crop_h])*overview_scale).astype(int)),(210,210,210),1)
        for point in self.history:
            cv2.circle(overview,tuple(np.rint(np.array(point)*overview_scale).astype(int)),2,(210,80,210),-1)
        outside=draw_tracks(overview,self.overlay.get('tracks',{}),overview_scale,(map_height,map_width))
        if candidate is not None:
            cv2.drawMarker(overview,tuple(np.rint(np.array(candidate)*overview_scale).astype(int)),color,cv2.MARKER_CROSS,14,2)
        out[oy:oy+overview.shape[0],ox:ox+overview.shape[1]]=overview
        legend=[(1180,'FW-VINS',(255,185,30)),(1320,'融合',(70,235,70)),(1450,'FW-VPS',(210,80,210))] if self.fusion_enabled else [(1180,'FW-VPS确认地表点',(210,80,210))]
        for x,label,c in legend:
            self.text(out,label,(x,520),c,.51)
        rates=self.overlay.get('rates',{})
        def number(value):return '--' if value is None else f'{value:.2f}'
        self.text(out,f'匹配尝试 {self.overlay.get("attempts",0)}｜发布 {len(self.history)}',(1180,546),scale=.48)
        self.text(out,'位置轨迹仅作运行观察，不进行精度评分',(1180,570),scale=.46)
        self.text(out,f'地图时刻 {number(self.overlay.get("bag_s"))}秒',(1180,594),scale=.46)
        self.text(out,f'原生 {number(rates.get("raw",{}).get("messages_hz"))}Hz｜FW-UKF输入 {number(rates.get("ukf_input",{}).get("messages_hz"))}Hz',(1180,618),scale=.46)
        self.text(out,f'计算P95 {number(self.overlay.get("compute_p95_ms"))}ms｜端到端 {number(self.overlay.get("end_to_end_p95_ms"))}ms',(1180,642),scale=.45)
        if self.fusion_enabled:
            state=self.fusion_status
            alignment=self.overlay.get('alignment',state['alignment'])
            label={'locked':'已对齐','waiting':'等待对齐','calibrating':'正在对齐','reset':'重置后等待对齐'}.get(alignment,'等待对齐')
            warning=f'轨迹超出底图：FW-VINS {outside.get("vins",0)}／融合 {outside.get("fused",0)}' if any(outside.values()) else label+'；紫点为FW-VPS地表定位'
            self.text(out,warning,(1180,666),scale=.46)
        else:self.text(out, '独立模式不进行机体位置补偿', (1180,666), scale=.47)
        self.text(out,self.gates_label+f'｜发布 {len(self.history)}/{self.overlay.get("attempts",0)}｜融合输出 {self.fusion_status["fused_count"]}｜绘图 {self.render_ms:.1f}ms',(15,678),scale=.55)
        strategy='朝向＋尺度＋缓存'
        extra=f'本帧假设 {len(details.get("alignment_attempts",[]))}｜参考／查询缓存命中 {details.get("reference_cache_hits",0)}/{details.get("query_cache_hits",0)}'
        self.text(out,f'策略：{strategy}｜核 {details.get("kernel_size_px","--")}像素／{details.get("kernel_angle_deg",0):.1f}度｜{extra}｜红色连线不代表定位有效',(15,708),scale=.54)
        replay='联合运行不允许跳转' if self.fusion_enabled else f'R：从{self.start_s:g}秒重播'
        self.text(out, f'空格：暂停／继续　{replay}　A：切换候选连线　S：保存截图　Q／ESC：退出', (15,746), scale=.60)
        self.text(out, self.footer_label, (15,779), (0,210,255),.59)
        self.render_ms=(time.perf_counter()-started)*1000
        self.canvas = out
        return out
