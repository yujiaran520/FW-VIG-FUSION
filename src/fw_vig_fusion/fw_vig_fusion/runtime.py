"""Start the existing VINS/adapter/UKF/recorder beside the in-process VPS viewer.

Never copies or rewrites VINS configuration. Its relative output is isolated by
giving ONLY the VINS child a fresh working directory; camera files still resolve
against the original absolute configuration path in the existing VINS binary.
"""
import os
from pathlib import Path
import signal
import subprocess
import sys

import cv2
from ament_index_python.packages import get_package_prefix
import yaml
from fw_vig_fusion.configuration import vio_throttle_parameters

ROOT = Path(__file__).resolve().parents[3]


def stop(process):
    if process is None or process.poll() is not None:return
    os.killpg(process.pid,signal.SIGINT)
    try:process.wait(timeout=15)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid,signal.SIGTERM)
        try:process.wait(timeout=8)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid,signal.SIGKILL)
            process.wait()


def ros_parameter_args(parameters):
    """Keep array YAML on one line; truncating wrapped K/T arrays breaks ROS CLI."""
    arguments=[]
    for key,value in parameters.items():
        arguments+=['-p',f'{key}:={yaml.safe_dump(value,default_flow_style=True,width=1000000).splitlines()[0]}']
    return arguments


def isolate_vins_output(config_file, session_directory):
    fs=cv2.FileStorage(str(config_file),cv2.FILE_STORAGE_READ)
    try:
        if not fs.isOpened():raise ValueError('Cannot read original VINS configuration')
        output=Path(fs.getNode('output_path').string())
    finally:fs.release()
    if output.is_absolute() or str(output) in ('','.'):raise ValueError('Isolation requires a nonempty relative VINS output_path')
    cwd=(Path(session_directory)/'vins_cwd').resolve()
    destination=(cwd/output).resolve()
    if not destination.is_relative_to(cwd):raise ValueError('VINS output_path would escape the isolated working directory')
    cwd.mkdir(parents=True,exist_ok=False)
    destination.mkdir(parents=True,exist_ok=False)
    return cwd,destination


class FusionRuntime:
    def __init__(self,cfg,camera,directory,log):
        if not cfg['use_sim_time'] or not cfg['geometry']['enabled']:
            raise ValueError('Live FGI fusion requires simulation time and the configured ground-point compensation')
        self.log,self.children=log,[]
        self.cwd,self.output=isolate_vins_output(cfg['vins']['config_file'],directory)
        self.record_directory=Path(directory)/'trajectories'
        self.record_directory.mkdir(exist_ok=False)
        throttle=vio_throttle_parameters(cfg)
        self.metadata={'vins_original_config':cfg['vins']['config_file'],
            'vins_native_backend_frequency_hz':throttle['source_frequency_hz'],
            'ukf_vio_input':throttle,
            'vins_isolated_cwd':str(self.cwd),'vins_output_directory':str(self.output),
            'record_directory':str(self.record_directory),'config_copied_or_modified':False}
        frame=cfg['vps']['frame_id'];ground=cfg['vps'].get('ground_topic','/odometry/vps_ground')
        adapter=dict(cfg['alignment'])
        adapter.update({key:value for key,value in cfg['geometry'].items() if key!='enabled'})
        adapter.update({key:camera[key] for key in ('camera_matrix','body_T_cam','probe_pixel')})
        origin=cfg['experiment']['bag_start_unix_s']
        adapter.update(use_sim_time=True,geometry_enabled=True,raw_topic=cfg['vins']['odometry_topic'],
            vps_topic=ground,corrected_vps_topic=cfg['vps']['output_topic'],map_frame=frame,
            cruise_start_unix_s=origin+cfg['experiment']['cruise_start_s'],
            cruise_end_unix_s=origin+cfg['experiment']['cruise_end_s'])
        ukf={key:value for key,value in cfg['ukf'].items() if key!='output_topic'}
        ukf.update(use_sim_time=True,odom_frame=frame,base_link_frame=frame)
        binary=Path(get_package_prefix(cfg['vins']['package']))/'lib'/cfg['vins']['package']/cfg['vins']['executable']
        self.commands=[('fw_vig_fusion','fw_vins_process.py',dict(binary=str(binary),config_file=cfg['vins']['config_file'],
            workspace_root=str(self.cwd),child_use_sim_time=True,allow_result_overwrite=False),[]),
            ('fw_vig_fusion','vio_adapter.py',adapter,[]),
            ('fw_vig_fusion','vio_throttle.py',throttle,[]),
            ('fw_ukf','fw_ukf_node',ukf,[('/odometry/vio',throttle['output_topic']),('/odometry/vps',cfg['vps']['output_topic']),
                ('/topic/sensor/odom_state',cfg['ukf']['output_topic'])]),
            ('fw_vig_fusion','record_trajectories.py',dict(use_sim_time=True,directory=str(self.record_directory),
                raw_topic=cfg['vins']['odometry_topic'],vio_topic=adapter['output_topic'],ukf_vio_topic=throttle['output_topic'],ground_topic=ground,
                vps_topic=cfg['vps']['output_topic'],fused_topic=cfg['ukf']['output_topic']),[])]

    def start(self):
        for package,executable,params,remaps in self.commands:
            path=Path(get_package_prefix(package))/'lib'/package/executable
            if not path.is_file():raise FileNotFoundError(path)
            command=([sys.executable,str(path)] if path.suffix=='.py' else [str(path)])+['--ros-args']
            command+=ros_parameter_args(params)
            for source,target in remaps:command+=['-r',f'{source}:={target}']
            self.children.append((executable,subprocess.Popen(command,stdout=self.log,stderr=subprocess.STDOUT,start_new_session=True)))

    def check(self):
        for name,process in self.children:
            if process.poll() is not None:raise RuntimeError(f'Fusion component {name} exited ({process.returncode}); inspect processes.log')

    def close(self):
        for _,process in reversed(self.children):stop(process)
        return self.metadata
