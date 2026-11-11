#!/usr/bin/env python3
"""Interactive VPS replay, optionally alongside the existing VINS and UKF.

Read the shared master/calibration, use the CUDA left rectifier and the actual
FwVpsNode. No tuning or fake fixes for display. Space pauses the bag itself.
"""
import argparse
from contextlib import ExitStack
from dataclasses import asdict
from datetime import datetime,timezone
import json
import math
import os
from pathlib import Path
import subprocess
import time

import cv2
import rclpy
from rcl_interfaces.srv import GetParameters
from rosbag2_interfaces.srv import Pause,Resume,Seek

from fw_map.georeference import ProjectedMap
from fw_map.map_provider import validate_local_map
from fw_vps.fw_vps_node import FwVpsNode
from fw_vps.alignment import ALIGNMENT_METHOD,AlignmentOptions
from fw_vps.visualization import MatchView,WINDOW_TITLE,X11WindowWatcher
from fw_vig_fusion.configuration import load_config,camera_setup,camera_topic
from fw_vig_fusion.runtime import ROOT,stop,ros_parameter_args,FusionRuntime
from fw_vig_fusion.bag_storage import playback_bag


def replay_window(cfg,start,end,full_sequence=False):
    """Whole-bag viewing never extends the calibrated cruise matching envelope."""
    experiment=cfg['experiment']
    if full_sequence:
        if start is not None or end is not None:
            raise ValueError('--full-sequence cannot be combined with --start/--end')
        import yaml
        metadata=yaml.safe_load((Path(experiment['bag'])/'metadata.yaml').read_text())['rosbag2_bagfile_information']
        start,end=0.,metadata['duration']['nanoseconds']/1e9
        active_start,active_end=experiment['cruise_start_s'],min(end,experiment['cruise_end_s'])
    else:
        start=experiment['cruise_start_s'] if start is None else start
        end=experiment['cruise_end_s'] if end is None else end
        active_start,active_end=start,end
    if not all(math.isfinite(x) for x in (start,end,active_start,active_end)) or not 0<=start<=active_start<active_end<=end:
        raise ValueError('Replay offsets must be finite with 0 <= start <= active_start < active_end <= end')
    return start,end,active_start,active_end


def auto_close_due(finished_at,now,delay):
    if delay is not None and (not math.isfinite(delay) or not 0<=delay<=10):
        raise ValueError('Auto-close delay must be finite and between 0 and 10 seconds')
    return finished_at is not None and delay is not None and now-finished_at>=delay


class ReplayControls:
    def __init__(self,node,view,origin,start,rate=1.):
        self.node,self.view,self.origin,self.start=node,view,origin,start
        self.rate=rate
        self.pause_client=node.create_client(Pause,'/rosbag2_player/pause')
        self.resume_client=node.create_client(Resume,'/rosbag2_player/resume')
        self.seek_client=node.create_client(Seek,'/rosbag2_player/seek')
        self.pending=None
        self.paused=False
        self.end_reached=False
        self.ignore_end_until=0.

    def pause(self,reason='已暂停'):
        if self.pending is not None or not self.pause_client.service_is_ready():return False
        self.view.frozen=True
        self.view.playback='正在暂停'
        self.pending=self.pause_client.call_async(Pause.Request())
        def done(future):
            self.pending=None
            if future.exception() is not None:
                self.view.playback='暂停服务失败';self.view.frozen=False;return
            self.paused=True;self.view.playback=reason
        self.pending.add_done_callback(done)
        return True

    def resume(self):
        if self.pending is not None or not self.resume_client.service_is_ready():return False
        self.pending=self.resume_client.call_async(Resume.Request())
        def done(future):
            self.pending=None
            if future.exception() is not None:self.view.playback='继续服务失败';return
            self.paused=False;self.view.frozen=False;self.view.playback=f'正在播放 {self.rate:g}倍'
        self.pending.add_done_callback(done)
        return True

    def restart(self):
        if self.pending is not None or not self.seek_client.service_is_ready():return False
        request=Seek.Request()
        # Seek selects original records; it does not manufacture new header timestamps.
        ns=round((self.origin+self.start)*1e9)
        request.time.sec,request.time.nanosec=divmod(ns,10**9)
        self.pending=self.seek_client.call_async(request)
        self.view.playback=f'正在跳转至{self.start:g}秒'
        def done(future):
            self.pending=None
            if future.exception() is not None or not future.result().success:
                self.view.playback='跳转失败';return
            self.ignore_end_until=time.monotonic()+2
            self.end_reached=False
            self.view.history.clear()
            self.view.frozen=False
            if self.paused:self.resume()
            else:self.view.playback=f'正在播放 {self.rate:g}倍'
        self.pending.add_done_callback(done)
        return True


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=ROOT/'src/fw_vig_fusion/config/fgi_vig_fusion.yaml')
    parser.add_argument('--start',type=float,default=None,help='Start offset in the configured bag, seconds')
    parser.add_argument('--end',type=float,default=None,help='End offset in the configured bag, seconds')
    parser.add_argument('--no-auto-pause',action='store_true')
    parser.add_argument('--backend',choices=['classical','onnx'],default=None,
                        help='Temporary matcher override; ONNX uses the same scheduling/search/quality pipeline')
    parser.add_argument('--output-directory',type=Path,default=None,help='New directory; refuses overwrite')
    parser.add_argument('--with-fusion',action='store_true',help='Also start unchanged VINS, alignment, UKF and protected trajectory recording')
    parser.add_argument('--rate',type=float,choices=[0.5,1.0],default=1.)
    parser.add_argument('--auto-close-after',type=float,default=None,help='Automatically close 0–10 seconds after playback finishes')
    parser.add_argument('--full-sequence',action='store_true',help='Play the complete bag; retain the original cruise-only matching window')
    args=parser.parse_args()
    auto_close_due(None,0.,args.auto_close_after)
    os.environ.setdefault('ROS_DOMAIN_ID',str(30+os.getpid()%150))
    os.environ['ROS_LOCALHOST_ONLY']='1'
    if args.with_fusion or args.full_sequence:args.no_auto_pause=True
    if not os.environ.get('DISPLAY'):raise RuntimeError('An X11 DISPLAY is required')
    cfg=load_config(args.config);camera=camera_setup(cfg)
    args.start,args.end,active_start,active_end=replay_window(cfg,args.start,args.end,args.full_sequence)
    if args.backend:cfg['vps']['backend']=args.backend
    validate_local_map(cfg['vps']['reference_image'])  # Never downloads, even if download approval exists.
    if args.with_fusion and (camera_topic(cfg)!=camera['output_topic'] or not cfg['preprocessing']['use_gpu']):
        raise ValueError('Fusion requires shared CUDA-undistorted left images')
    reference=ProjectedMap(cfg['vps']['reference_image'],cfg['vps']['origin_override'],
        cfg['vps']['origin_easting'],cfg['vps']['origin_northing'])
    map_bgr=reference.read_bgr()
    sidecar=Path(str(reference.path)+'.mapbox.json')
    provenance=json.loads(sidecar.read_text()) if sidecar.exists() else {}
    origin=cfg['experiment']['bag_start_unix_s']
    from fw_vps.parameters import matcher_parameters
    params=dict(matcher_parameters(cfg['vps']),camera_topic=camera['output_topic'],camera_compressed=False,
        ref_tile_path=cfg['vps']['reference_image'],output_frame=cfg['vps']['frame_id'],use_sim_time=True,
        origin_override=cfg['vps']['origin_override'],origin_easting=float(cfg['vps']['origin_easting']),
        origin_northing=float(cfg['vps']['origin_northing']),active_start_unix_s=origin+active_start,
        active_end_unix_s=origin+active_end,
        ground_sample_distance_m=cfg['geometry']['height_m']/math.sqrt(camera['camera_matrix'][0]*camera['camera_matrix'][4]))
    from fw_vps.prediction import prediction_parameters
    params.update(prediction_parameters(cfg['vps'],camera,cfg['geometry']['height_m']))
    if cfg['vps']['backend']=='onnx':
        from fw_vps.onnx_matching import onnx_parameters
        params.update(onnx_parameters(cfg['vps']))
    ground_topic=cfg['vps'].get('ground_topic','/odometry/vps_ground')
    ros_args=['--ros-args','-r',f'~/fix/odometry:={ground_topic}']
    ros_args+=ros_parameter_args(params)
    directory=(args.output_directory.resolve() if args.output_directory else
        ROOT/'results/visualization_runs'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ'))
    directory.mkdir(parents=True,exist_ok=False)
    window_title='FW-VIG-FUSION：实时匹配与地图轨迹对比' if args.with_fusion else WINDOW_TITLE
    replay_start=0. if args.with_fusion else args.start
    session={'kind':f'{"VPS+VINS+UKF" if args.with_fusion else "VPS-only"} interactive replay',
        'rate':args.rate,'pid':os.getpid(),'ros_domain_id':os.environ['ROS_DOMAIN_ID'],
        'window':window_title,'start_bag_s':args.start,'replay_start_bag_s':replay_start,
        'end_bag_s':args.end,
        'active_match_start_bag_s':active_start,'active_match_end_bag_s':active_end,
        'full_sequence':args.full_sequence,'auto_close_after_s':args.auto_close_after,
        'vins_started':False,'ukf_started':False,'rviz_started':False,'gnss_replayed':False,
        'camera_topic':camera['output_topic'],'matching_interval_ms':params['match_interval_ms'],
        'matching_backend':cfg['vps']['backend'],
        'min_inliers':params['min_inliers'],'min_inlier_ratio':params['min_inlier_ratio'],
        'confirmation_frames':params['confirmation_frames'],
        'onnx_settings':dict(cfg['vps'].get('onnx',{})) if cfg['vps']['backend']=='onnx' else None,
        'search_strategy':ALIGNMENT_METHOD,
        'alignment_options':{key:params.get('alignment_'+key,value) for key,value in asdict(AlignmentOptions()).items()},
        'confirmation':'consecutive exposure + position + rotation',
        'auto_pause_first_fix':not args.no_auto_pause,'map_expires_utc':provenance.get('expires_utc'),
        'display_period_s':params['match_interval_ms']/1000./args.rate}
    view=MatchView(map_bgr,origin,args.start)
    view.set_matcher_labels(cfg['vps']['backend'],params.get('detector','akaze'),params.get('hamming_backend','cpu'))
    session.update(visual_descriptor=view.descriptor_label,visual_matcher=view.matcher_label)
    (directory/'session.json').write_text(json.dumps(session,indent=2)+'\n')
    matcher_label=('SuperPoint＋LightGlue／ORT CUDA' if cfg['vps']['backend']=='onnx' else
        f'AKAZE／CPU＋Hamming／{params.get("hamming_backend","cpu").upper()}')
    view.pipeline_label=f'{args.rate:g}倍回放｜{matcher_label}｜共享CUDA左图'
    view.pipeline_label+='｜朝向＋尺度＋缓存'
    view.fusion_enabled=args.with_fusion
    view.footer_label=(f'从0秒初始化，VPS从{args.start:g}秒开始｜底图：Mapbox／影像提供商｜只读运行轨迹'
        if args.with_fusion else f'{"连续回放" if args.no_auto_pause else "首次定位后暂停"}｜底图：Mapbox／影像提供商｜空格继续')
    if args.full_sequence:
        view.footer_label=f'全序列0–{args.end:.1f}秒｜仅{active_start:g}–{active_end:g}秒巡航段匹配｜不使用GNSS／VINS／UKF' if not args.with_fusion else view.footer_label
    view.gates_label=f'门槛：{params["min_inliers"]}独立内点、{100*params["min_inlier_ratio"]:g}%内点率＋几何校验＋{params["confirmation_frames"]}次确认'
    def display(canvas):
        cv2.imshow(window_title,canvas)
    cv2.namedWindow(window_title,cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_title,1640,800)
    cv2.moveWindow(window_title,40,60)
    display(view.render());cv2.waitKey(1)
    watcher=X11WindowWatcher(window_title)
    print('VPS_MODE:',window_title,flush=True)
    print('VPS_GUI_RESULTS:',directory,flush=True)
    node=rectifier=player=fusion=monitor=None
    log=(directory/'processes.log').open('x')
    diagnostic_log=(directory/'diagnostics.jsonl').open('x')
    rclpy.init(args=ros_args)
    status='starting'
    auto_pending=False;auto_done=False
    finished_at=finished_utc=None
    playback=ExitStack()
    try:
        node=FwVpsNode()
        node.matcher.capture_debug=True
        controls=ReplayControls(node,view,origin,args.start,args.rate)
        if args.with_fusion:
            fusion=FusionRuntime(cfg,camera,directory,log)
            monitor=subprocess.Popen(['ros2','run','fw_vig_fusion','view_monitor.py','--config',str(args.config.resolve()),
                '--directory',str(directory),'--period',str(session['display_period_s'])],stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            fusion.start()
            session.update(vins_started=True,ukf_started=True,fusion=fusion.metadata)
            (directory/'session.json').write_text(json.dumps(session,indent=2)+'\n')
        def on_match(image,probe,details,trace):
            nonlocal auto_pending
            diagnostic_log.write(json.dumps(details)+'\n');diagnostic_log.flush()
            view.update(image,probe,details,trace)
            if not args.no_auto_pause and not auto_done and details['result']=='accepted_ground_point':auto_pending=True
        node.match_observer=on_match
        command=['ros2','run','fw_vig_fusion','rectify_left','--ros-args','-p','use_sim_time:=true',
            '-p','use_gpu:=true','-p',f'raw_calibration:={camera["raw_calibration"]}',
            '-p',f'output_calibration:={camera["output_calibration"]}',
            '-p',f'input_topic:={camera["input_topic"]}','-p',f'output_topic:={camera["output_topic"]}']
        rectifier=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        client=node.create_client(GetParameters,'/fw_left_rectifier/get_parameters')
        future=None;ready=False;deadline=time.monotonic()+20
        while time.monotonic()<deadline and not ready:
            if rectifier.poll() is not None:raise RuntimeError('CUDA rectifier exited; inspect processes.log')
            if future is None and client.service_is_ready():future=client.call_async(GetParameters.Request(names=['use_sim_time']))
            rclpy.spin_once(node,timeout_sec=.02)
            display(view.render())
            key=cv2.waitKey(1)&255
            if key in (27,ord('q')):status='closed_before_replay';return
            if not watcher.is_open():status='window_closed';return
            if future is not None and future.done():ready=bool(future.result() and future.result().values[0].bool_value)
        node.destroy_client(client)
        if not ready:raise RuntimeError('CUDA rectifier startup timed out')
        if fusion is not None:
            for name in ('fw_vins_estimator','fw_vio_adapter','fw_vio_throttle','fw_ukf_node','fw_trajectory_recorder'):
                client=node.create_client(GetParameters,f'/{name}/get_parameters')
                future=None;ready=False;deadline=time.monotonic()+30
                while time.monotonic()<deadline and not ready:
                    fusion.check()
                    if future is None and client.service_is_ready():future=client.call_async(GetParameters.Request(names=['use_sim_time']))
                    rclpy.spin_once(node,timeout_sec=.02)
                    display(view.render())
                    key=cv2.waitKey(1)&255
                    if key in (27,ord('q')) or not watcher.is_open():status='closed_before_replay';return
                    if future is not None and future.done():
                        ready=bool(future.result() and future.result().values[0].bool_value)
                        if not ready:future=None
                node.destroy_client(client)
                if not ready:raise RuntimeError(f'{name} simulation-clock startup timed out')
        if monitor is not None:
            deadline=time.monotonic()+40.
            while not (directory/'view_overlay.json').is_file():
                if monitor.poll() is not None:raise RuntimeError('只读轨迹监视进程未启动；检查processes.log')
                if time.monotonic()>deadline:raise TimeoutError('只读轨迹监视启动超时')
                rclpy.spin_once(node,timeout_sec=.02)
                cv2.waitKey(1)
                if not watcher.is_open():status='closed_before_replay';return
        readable_bag=playback.enter_context(playback_bag(cfg['experiment']['bag']))
        command=['ros2','bag','play',str(readable_bag),'--clock','100','--rate',str(args.rate),
            '--start-offset',str(replay_start),'--delay','2.0','--disable-keyboard-controls',
            '--topics',camera['input_topic']]
        if fusion is not None:
            fs=cv2.FileStorage(cfg['vins']['config_file'],cv2.FILE_STORAGE_READ)
            try:imu_topic=fs.getNode('imu_topic').string()
            finally:fs.release()
            if not imu_topic:raise ValueError('Missing IMU topic in original VINS config')
            command.append(imu_topic)
        (directory/'playback_command.json').write_text(json.dumps(command,indent=2)+'\n')
        player=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        view.playback=f'正在播放 {args.rate:g}倍';status='running';last_state_write=last_render=0.
        while rclpy.ok():
            rclpy.spin_once(node,timeout_sec=.01)
            now=time.monotonic()
            if not watcher.is_open():status='window_closed';break
            if rectifier.poll() is not None:raise RuntimeError('CUDA rectifier stopped')
            if fusion is not None:fusion.check()
            if monitor is not None and monitor.poll() is not None:raise RuntimeError('只读轨迹监视进程已退出')
            if player.poll() is not None:
                if player.returncode:raise RuntimeError('Bag playback failed; inspect processes.log')
                if finished_at is None:
                    finished_at=now;finished_utc=datetime.now(timezone.utc).isoformat()
                status='playback_finished'
                controls.end_reached=controls.paused=True
                view.playback=('全序列播放完毕；Q／ESC退出' if args.auto_close_after is None else
                    f'全序列播放完毕；{max(0.,args.auto_close_after-(now-finished_at)):.1f}秒后自动关闭')
                if auto_close_due(finished_at,now,args.auto_close_after):
                    status='auto_closed_after_playback';break
            if provenance.get('expires_unix_s') and time.time()>=provenance['expires_unix_s']:
                status='map_cache_expired';break
            if auto_pending and controls.pause('首次定位后暂停；空格继续'):
                auto_pending=False;auto_done=True
            bag_now=node.get_clock().now().nanoseconds*1e-9
            if (bag_now>=origin+args.end and now>controls.ignore_end_until and not controls.end_reached
                    and not controls.paused and controls.pending is None):
                if controls.pause('所选时段已结束；可保存截图或关闭窗口'):controls.end_reached=True
            if now-last_render>=session['display_period_s']:
                if monitor is not None:
                    view.overlay=json.loads((directory/'view_overlay.json').read_text())
                    counts=view.overlay.get('counts',{})
                    view.fusion_status.update(alignment=view.overlay.get('alignment','waiting'),raw_count=counts.get('raw',0),
                        body_count=counts.get('body',0),fused_count=counts.get('fused',0))
                else:view.overlay['bag_s']=bag_now-origin
                if args.full_sequence and not view.frozen and node._latest_stamp is not None:
                    stamp=node._latest_stamp
                    epoch=stamp.sec+stamp.nanosec*1e-9
                    if not origin+active_start<=epoch<=origin+active_end:
                        image=node._latest_frame
                        view.image=image.copy();view.probe=(image.shape[1]/2.,image.shape[0]/2.)
                        view.details={'result':'outside_matching_window','stamp':epoch}
                        view.trace=None  # Preview only: no match attempt, candidate or history update.
                display(view.render())
                last_render=now
            key=cv2.waitKey(1)&255
            if key in (27,ord('q')):status='closed_by_user';break
            if key==ord(' '):
                if controls.end_reached:
                    if not args.with_fusion and controls.restart():auto_done=False
                elif controls.paused:controls.resume()
                else:controls.pause()
            elif key==ord('r'):
                if not args.with_fusion and controls.restart():auto_done=False
            elif key==ord('a'):view.show_all=not view.show_all
            elif key==ord('s'):
                stamp=datetime.now(timezone.utc).strftime('%H%M%S.%f')
                cv2.imwrite(str(directory/f'snapshot_{stamp}.png'),view.render())
                (directory/f'snapshot_{stamp}.json').write_text(json.dumps({'details':view.details,
                    'map_cache_expires_utc':provenance.get('expires_utc'),'local_diagnostic_only':True},indent=2)+'\n')
            if now-last_state_write>=1:
                (directory/'status.json').write_text(json.dumps({'state':status,'playback':view.playback,
                    'paused':controls.paused,'last_result':view.details,'published_count':len(view.history),
                    'bag_offset_s':bag_now-origin,'fusion':view.fusion_status,
                     'render_ms':view.render_ms},indent=2)+'\n')
                last_state_write=now
    except KeyboardInterrupt:status='interrupted'
    except Exception:
        status='error'
        raise
    finally:
        cv2.destroyAllWindows()
        watcher.close()
        stop(player);stop(rectifier)
        playback.close()
        if fusion is not None:
            session['fusion']=fusion.close()
            (directory/'session.json').write_text(json.dumps(session,indent=2)+'\n')
        if node is not None:node.destroy_node()
        stop(monitor)
        if rclpy.ok():rclpy.shutdown()
        log.close();diagnostic_log.close()
        (directory/'completion.json').write_text(json.dumps({'state':status,'published_count':len(view.history),
            'playback_finished_utc':finished_utc,'closed_utc':datetime.now(timezone.utc).isoformat()},indent=2)+'\n')
        print('VPS_GUI_STOPPED:',status,flush=True)


if __name__=='__main__':main()
