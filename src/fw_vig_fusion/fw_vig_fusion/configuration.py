"""Read the master file without modifying or duplicating the VINS configuration."""
import math
import os
from pathlib import Path

import yaml


def resolve_path(value, base):
    path = Path(os.path.expandvars(os.path.expanduser(str(value))))
    return (path if path.is_absolute() else Path(base) / path).resolve()


def load_config(filename):
    filename = Path(filename).expanduser().resolve()
    with filename.open() as stream:
        try:
            cfg = yaml.safe_load(stream)
        except yaml.YAMLError:
            raise ValueError('总配置 YAML 格式错误，请检查缩进/引号；为保护凭据不显示配置原文') from None
    if not isinstance(cfg, dict):
        raise ValueError('总配置必须是 YAML mapping')
    if cfg.get('schema_version', 1) not in (1, 2):
        raise ValueError('不支持的配置schema_version')
    profile = cfg.get('profile', {})
    if not isinstance(profile, dict):
        raise ValueError('profile必须是mapping')
    if 'ready' in profile and type(profile['ready']) is not bool:
        raise ValueError('profile.ready必须是true/false')
    if profile.get('ready') is False:
        raise ValueError('该数据集配置尚未验证，禁止启动；请先补全标定、地图和实验窗口并完成独立验证')
    for key in ('vins', 'vps', 'alignment', 'ukf'):
        if not isinstance(cfg.get(key), dict):
            raise ValueError(f'总配置缺少 {key} mapping')
    root = resolve_path(cfg.get('workspace_root', '.'), filename.parent)
    cfg['workspace_root'] = str(root)
    cfg['vins']['config_file'] = str(resolve_path(cfg['vins']['config_file'], root))
    if 'backend_frequency_hz' in cfg['vins']:
        raise ValueError('vins.backend_frequency_hz 已移除；后端沿用原YAML，请用 vins.ukf_input_frequency_hz 节流UKF支路')
    rate = float(cfg['vins'].get('ukf_input_frequency_hz', 0.0))
    if not math.isfinite(rate) or rate < 0:
        raise ValueError('vins.ukf_input_frequency_hz must be finite and non-negative')
    cfg['vins']['ukf_input_frequency_hz'] = rate
    topic = cfg['vins'].setdefault('ukf_input_topic', '/odometry/vio_ukf')
    if not isinstance(topic, str) or not topic.strip() or topic == cfg['alignment']['output_topic']:
        raise ValueError('vins.ukf_input_topic must be nonempty and differ from alignment.output_topic')
    for key in ('enabled',):
        for section in ('vins', 'vps'):
            if type(cfg[section].get(key)) is not bool:
                raise ValueError(f'{section}.{key} 必须是 true/false')
    if type(cfg.get('use_sim_time')) is not bool:
        raise ValueError('use_sim_time 必须是 true/false')
    if cfg['vps']['backend'] not in ('classical', 'onnx'):
        raise ValueError('vps.backend 必须是 classical 或 onnx')
    from fw_vps.parameters import matcher_parameters
    matcher_parameters(cfg['vps'])
    from fw_vps.prediction import PredictionOptions, prediction_settings
    prediction = prediction_settings(cfg['vps'])
    try:
        prediction_options = PredictionOptions(**prediction)
        prediction_options.validate()
    except TypeError:
        raise ValueError('Unknown vps.prediction option') from None
    if prediction_options.enabled and prediction_options.frame_id != cfg['vps']['frame_id']:
        raise ValueError('vps.prediction.frame_id must equal vps.frame_id')
    if prediction_options.enabled and prediction_options.topic in (
            cfg['vps']['output_topic'], cfg['vps'].get('ground_topic'), cfg['ukf']['output_topic']):
        raise ValueError('VINS prediction input must not be VPS or fused feedback')
    experiment = cfg.get('experiment', {})
    if experiment:
        if experiment.get('playback_rate') != 1.0 or experiment.get('rviz') is not False or experiment.get('loop_closure') is not False:
            raise ValueError('FGI方案固定为1.0x、无RViz、关闭闭环')
        experiment['bag'] = str(resolve_path(experiment['bag'], root))
        start, end = experiment['cruise_start_s'], experiment['cruise_end_s']
        if not 0 <= start < end or not all(math.isfinite(float(v)) for v in (start, end)):
            raise ValueError('巡航窗口必须满足 0 <= start < end')
        # Read the bag origin to express a fixed experiment window; no timing audit or rewriting.
        metadata = Path(experiment['bag']) / 'metadata.yaml'
        with metadata.open() as stream:
            information = yaml.safe_load(stream)['rosbag2_bagfile_information']
        experiment['bag_start_unix_s'] = information['starting_time']['nanoseconds_since_epoch'] * 1e-9
    map_config = cfg['vps'].setdefault('map', {'source': 'offline'})
    if not isinstance(map_config, dict) or map_config.get('source', 'offline') not in ('offline', 'mapbox'):
        raise ValueError('vps.map.source 必须是 offline 或 mapbox')
    if not isinstance(map_config.get('mapbox', {}), dict):
        raise ValueError('vps.map.mapbox 必须是 mapping')
    yaw = cfg['alignment'].get('yaw_deg')
    if not isinstance(yaw, (float, int)) or not math.isfinite(yaw):
        raise ValueError('alignment.yaw_deg 必须是有限数值')
    if cfg['alignment'].get('mode', 'fixed') not in ('fixed', 'auto_motion'):
        raise ValueError('alignment.mode 必须是 fixed 或 auto_motion')
    for section, keys in {
        'alignment': ('max_sync_error_s', 'history_seconds', 'position_variance_m2',
                      'velocity_variance_m2_s2'),
        'ukf': ('frequency', 'sensor_timeout_s'),
    }.items():
        for key in keys:
            value = float(cfg[section][key])
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f'{section}.{key} 必须 > 0 且有限')
    delay = float(cfg['ukf']['measurement_delay_s'])
    if not math.isfinite(delay) or delay < 0:
        raise ValueError('ukf.measurement_delay_s 必须 >= 0 且有限')
    if cfg['ukf']['sensor_timeout_s'] <= delay:
        raise ValueError('ukf.sensor_timeout_s 必须大于 measurement_delay_s')
    for key in ('reference_image',):
        if cfg['vps'].get(key):
            cfg['vps'][key] = str(resolve_path(cfg['vps'][key], root))
    for name in ('onnx_superpoint_path', 'onnx_lightglue_path'):
        value = cfg['vps'].get('onnx', {}).get(name)
        if value: cfg['vps']['onnx'][name] = str(resolve_path(value, root))
    return cfg


def native_backend_frequency_hz(cfg):
    """Read-only original VINS schedule; never an integration override."""
    import cv2
    fs = cv2.FileStorage(cfg['vins']['config_file'], cv2.FILE_STORAGE_READ)
    try:
        if not fs.isOpened():raise ValueError('Cannot read original VINS config')
        value = float(fs.getNode('freq').real())
    finally:fs.release()
    if not math.isfinite(value) or value < 0:raise ValueError('Invalid native VINS freq')
    return value


def vio_throttle_parameters(cfg):
    return dict(input_topic=cfg['alignment']['output_topic'],
        output_topic=cfg['vins']['ukf_input_topic'],frequency_hz=cfg['vins']['ukf_input_frequency_hz'],
        source_frequency_hz=native_backend_frequency_hz(cfg),use_sim_time=cfg['use_sim_time'])


def camera_setup(cfg):
    """Resolve only camera parameters from VINS; never copy/rewrite its config."""
    import cv2
    import numpy as np
    path = Path(cfg['vins']['config_file'])
    fs = cv2.FileStorage(str(path), cv2.FILE_STORAGE_READ)
    try:
        if not fs.isOpened():
            raise ValueError('无法读取引用的VINS配置')
        output = resolve_path(fs.getNode('cam0_calib').string(), path.parent)
        raw = resolve_path(fs.getNode('cam0_raw_calib').string(), path.parent)
        T = fs.getNode('body_T_cam0').mat()
        values = {'raw_calibration': str(raw), 'output_calibration': str(output),
                  'input_topic': fs.getNode('image0_raw_topic').string(),
                  'output_topic': fs.getNode('image0_topic').string(),
                  'imu_topic': fs.getNode('imu_topic').string()}
        if cfg.get('experiment'):
            if (fs.getNode('num_of_cam').real() != 1 or fs.getNode('imu').real() != 1 or
                    fs.getNode('use_gpu').real() != 1 or fs.getNode('use_gpu_acc_flow').real() != 1 or
                    fs.getNode('loop_closure_enabled').real() != 0):
                raise ValueError('FGI配置必须为单目+IMU、OpenCV CUDA、关闭闭环')
    finally:
        fs.release()
    fs = cv2.FileStorage(str(output), cv2.FILE_STORAGE_READ)
    try:
        if not fs.isOpened():
            raise ValueError('无法读取左图去畸变输出标定')
        p, d = fs.getNode('projection_parameters'), fs.getNode('distortion_parameters')
        fx, fy, cx, cy = [p.getNode(k).real() for k in ('fx', 'fy', 'cx', 'cy')]
        width, height = [int(fs.getNode(k).real()) for k in ('image_width', 'image_height')]
        if any(abs(d.getNode(k).real()) > 1e-12 for k in ('k1', 'k2', 'p1', 'p2')):
            raise ValueError('共享去畸变左图的VINS相机模型必须为零畸变')
    finally:
        fs.release()
    if T is None or T.shape != (4, 4) or not np.isfinite(T).all() or not values['input_topic'] or not values['output_topic']:
        raise ValueError('左图原始话题/目标话题/外参不完整')
    if values['input_topic'] == values['output_topic'] or fx <= 0 or fy <= 0:
        raise ValueError('共享去畸变输入输出必须不同，焦距必须为正')
    values.update({'camera_matrix': [fx, 0., cx, 0., fy, cy, 0., 0., 1.],
                   'body_T_cam': T.reshape(-1).tolist(), 'probe_pixel': [width/2., height/2.]})
    return values


def camera_topic(cfg):
    explicit = cfg['vps'].get('camera_topic', '')
    if explicit:
        return explicit
    import cv2
    filename = cfg['vins']['config_file']
    if not Path(filename).is_file():
        raise ValueError(f'现有 VINS 配置不存在：{filename}')
    storage = cv2.FileStorage(filename, cv2.FILE_STORAGE_READ)
    try:
        topic = storage.getNode('image0_topic').string()
    finally:
        storage.release()
    if not topic:
        raise ValueError('VINS 配置未提供 image0_topic；请显式设置 vps.camera_topic')
    return topic


def validate_runtime(cfg):
    if cfg['vins']['enabled'] and not Path(cfg['vins']['config_file']).is_file():
        raise ValueError(f"现有 VINS 配置不存在：{cfg['vins']['config_file']}")
    if not cfg['vps']['enabled']:
        return
    path = cfg['vps'].get('reference_image', '')
    if not path:
        raise ValueError('vps.reference_image must specify a local projected GeoTIFF')
    from fw_map.map_provider import validate_local_map
    try:
        cfg['vps']['reference_image'] = validate_local_map(path)
    except FileNotFoundError:
        raise ValueError('vps.reference_image 指定的独立参考地图不存在；'
                         '请先显式准备地图或提供本地米制投影 GeoTIFF') from None
    if cfg['vps']['backend'] == 'onnx':
        from fw_vps.onnx_matching import OnnxOptions, onnx_parameters, library
        settings = onnx_parameters(cfg['vps'])
        OnnxOptions(**{key: value for key, value in settings.items() if key.startswith('onnx_')}).validate()
        library() # Check local C++ bridge dependencies; no model inference here.
