from pathlib import Path

from ament_index_python.packages import get_package_prefix, get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction, RegisterEventHandler, EmitEvent
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

from fw_vig_fusion.configuration import load_config, camera_topic, camera_setup, validate_runtime, vio_throttle_parameters
from fw_vps.parameters import matcher_parameters
from fw_vps.prediction import prediction_settings


def _enabled(context, name, current):
    override = LaunchConfiguration(name).perform(context)
    if not override:
        return current
    if override not in ('true', 'false'):
        raise ValueError(f'{name} must be true or false')
    return override == 'true'


def _launch(context):
    cfg = load_config(LaunchConfiguration('config').perform(context))
    cfg['vins']['enabled'] = _enabled(context, 'start_vins', cfg['vins']['enabled'])
    cfg['vps']['enabled'] = _enabled(context, 'vps_enabled', cfg['vps']['enabled'])
    backend = LaunchConfiguration('backend').perform(context)
    if backend:
        if backend not in ('classical', 'onnx'):
            raise ValueError('backend must be classical or onnx')
        cfg['vps']['backend'] = backend
    validate_runtime(cfg)
    sim = {'use_sim_time': cfg['use_sim_time']}
    vps = cfg['vps']
    frame = vps['frame_id']
    actions = []
    camera = None
    if cfg.get('preprocessing', {}).get('enabled', False):
        camera = camera_setup(cfg)
        actions.append(Node(package='fw_vig_fusion', executable='rectify_left',
                            name='fw_left_rectifier', output='screen', parameters=[sim, {
                                key: camera[key] for key in ('raw_calibration', 'output_calibration',
                                                             'input_topic', 'output_topic')
                            }, {'use_gpu': cfg['preprocessing']['use_gpu']}]))
    if cfg['vins']['enabled']:
        v = cfg['vins']
        binary = Path(get_package_prefix(v['package'])) / 'lib' / v['package'] / v['executable']
        runner = Node(package='fw_vig_fusion', executable='fw_vins_process.py',
                      name='fw_vins_process', output='screen', parameters=[{
                          'binary': str(binary), 'config_file': v['config_file'],
                          'workspace_root': cfg['workspace_root'],
                           'child_use_sim_time': cfg['use_sim_time'],
                          'allow_result_overwrite': v.get('allow_result_overwrite', False),
                      }])
        actions.append(runner)
    adapter = dict(cfg['alignment'])
    geometry = cfg.get('geometry', {})
    active_geometry = geometry.get('enabled', False)
    # Use separate ground/body topics when the attitude correction is enabled.
    # Otherwise UKF receives the VPS ground position directly.
    ground_topic = vps.get('ground_topic', '/odometry/vps_ground') if active_geometry else vps['output_topic']
    adapter.update({'raw_topic': cfg['vins']['odometry_topic'],
                    'vps_topic': ground_topic, 'map_frame': frame,
                    'geometry_enabled': active_geometry, 'corrected_vps_topic': vps['output_topic']})
    if active_geometry:
        camera = camera or camera_setup(cfg)
        adapter.update({key: camera[key] for key in ('camera_matrix', 'body_T_cam', 'probe_pixel')})
        adapter.update({key: value for key, value in geometry.items() if key != 'enabled'})
        e = cfg['experiment']
        adapter.update({'cruise_start_unix_s': e['bag_start_unix_s'] + e['cruise_start_s'],
                        'cruise_end_unix_s': e['bag_start_unix_s'] + e['cruise_end_s']})
    actions.append(Node(package='fw_vig_fusion', executable='vio_adapter.py',
                        name='fw_vio_adapter', output='screen', parameters=[adapter, sim]))
    # Goal 3: decimate only the UKF branch, after time matching and SE(2) alignment.
    throttle=vio_throttle_parameters(cfg)
    actions.append(Node(package='fw_vig_fusion', executable='vio_throttle.py',
                        name='fw_vio_throttle', output='screen', parameters=[throttle]))
    ukf = {k: v for k, v in cfg['ukf'].items() if k != 'output_topic'}
    # State velocities are in the map axes, NOT in the physical body frame.
    ukf.update({'odom_frame': frame, 'base_link_frame': frame})
    actions.append(Node(package='fw_ukf', executable='fw_ukf_node', name='fw_ukf_node',
                        output='screen', parameters=[ukf, sim], remappings=[
                            ('/odometry/vio', throttle['output_topic']),
                            ('/odometry/vps', vps['output_topic']),
                            ('/topic/sensor/odom_state', cfg['ukf']['output_topic'])]))
    if vps['enabled']:
        common = {'camera_topic': camera_topic(cfg),
                  'camera_compressed': vps['camera_compressed'],
                  'origin_override': vps['origin_override'],
                  'origin_easting': float(vps['origin_easting']),
                  'origin_northing': float(vps['origin_northing'])}
        if camera and common['camera_topic'] != camera['output_topic']:
            raise ValueError('VINS和VPS必须使用同一张去畸变左图')
        if active_geometry:
            common.update({'active_start_unix_s': adapter['cruise_start_unix_s'],
                           'active_end_unix_s': adapter['cruise_end_unix_s']})
        params = dict(matcher_parameters(vps), **common)
        if prediction_settings(vps).get('enabled', False):
            from fw_vps.prediction import prediction_parameters
            camera = camera or camera_setup(cfg)
            params.update(prediction_parameters(vps,camera,geometry['height_m']))
        if vps['backend']=='onnx':
            from fw_vps.onnx_matching import onnx_parameters
            params.update(onnx_parameters(vps))
        if camera and active_geometry:
            # Derive scale prior from the referenced calibration and declared height.
            import math
            params['ground_sample_distance_m'] = geometry['height_m'] / math.sqrt(camera['camera_matrix'][0]*camera['camera_matrix'][4])
        params.update({'ref_tile_path': vps['reference_image'], 'output_frame': frame})
        actions.append(Node(package='fw_vps', executable='fw_vps_node.py',
                            name='fw_vps_node', output='screen', parameters=[params, sim],
                            remappings=[('~/fix/odometry', ground_topic)]))
    record_directory = LaunchConfiguration('record_directory').perform(context)
    if record_directory:
        actions.append(Node(package='fw_vig_fusion', executable='record_trajectories.py',
                            name='fw_trajectory_recorder', output='screen',
                            parameters=[sim, {'directory': record_directory,
                                 'raw_topic': cfg['vins']['odometry_topic'], 'vio_topic': adapter['output_topic'],
                                 'ukf_vio_topic': throttle['output_topic'],
                                'ground_topic': ground_topic, 'vps_topic': vps['output_topic'],
                                'fused_topic': cfg['ukf']['output_topic']}]))
    # Do not let playback continue with a silently dead rectifier/VPS/recorder/UKF.
    actions.extend([RegisterEventHandler(OnProcessExit(target_action=node,
        on_exit=[EmitEvent(event=Shutdown(reason='Localization component exited'))]))
        for node in list(actions) if isinstance(node, Node)])
    return actions


def generate_launch_description():
    default = str(Path(get_package_share_directory('fw_vig_fusion')) / 'config' / 'fgi_vig_fusion.yaml')
    return LaunchDescription([
        DeclareLaunchArgument('config', default_value=default, description='统一配置文件'),
        DeclareLaunchArgument('backend', default_value='', description='onnx | classical；空值使用总配置'),
        DeclareLaunchArgument('start_vins', default_value='', description='true | false；不修改 VINS 配置'),
        DeclareLaunchArgument('vps_enabled', default_value='', description='false 用于无地图的接口检查'),
        DeclareLaunchArgument('record_directory', default_value='', description='非空时记录各路轨迹，拒绝覆盖已有文件'),
        OpaqueFunction(function=_launch),
    ])
