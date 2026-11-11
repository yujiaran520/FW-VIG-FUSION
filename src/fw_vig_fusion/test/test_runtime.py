from pathlib import Path

import pytest

from fw_vig_fusion.runtime import isolate_vins_output,ros_parameter_args


def test_isolated_vins_cwd_preserves_existing_output_and_original_config(tmp_path):
    config=tmp_path/'camera.yaml'
    content='%YAML:1.0\noutput_path: results/flight\n'
    config.write_text(content)
    original=tmp_path/'results/flight/vio.csv'
    original.parent.mkdir(parents=True)
    original.write_text('previous trajectory')
    session=tmp_path/'new_session'
    cwd,output=isolate_vins_output(config,session)
    assert output==cwd/'results/flight'
    assert output.is_dir() and not (output/'vio.csv').exists()
    assert config.read_text()==content and original.read_text()=='previous trajectory'
    with pytest.raises(FileExistsError):isolate_vins_output(config,session)


@pytest.mark.parametrize('output',['/tmp/unsafe','../outside','.',''])
def test_isolation_rejects_absolute_or_escaping_output(tmp_path,output):
    config=tmp_path/'camera.yaml'
    config.write_text(f'%YAML:1.0\noutput_path: "{output}"\n')
    with pytest.raises(ValueError):isolate_vins_output(config,tmp_path/'session')


def test_long_camera_array_ros_parameters_are_never_truncated():
    import yaml
    values=[448.29308777949757,0.,301.68106404856,0.,447.9978999410104,242.76373276701213,0.,0.,1.]
    arguments=ros_parameter_args(dict(camera_matrix=values,body_T_cam=values*2))
    assert arguments[0]==arguments[2]=='-p'
    assert yaml.safe_load(arguments[1].split(':=',1)[1])==values
    assert yaml.safe_load(arguments[3].split(':=',1)[1])==values*2


def test_only_ukf_branch_is_throttled_and_vins_and_adapter_keep_native_inputs(tmp_path):
    from fw_vig_fusion.configuration import load_config,camera_setup
    from fw_vig_fusion.runtime import FusionRuntime
    from io import StringIO
    root=Path(__file__).resolve().parents[3]
    cfg=load_config(root/'src/fw_vig_fusion/config/fgi_vig_fusion.yaml')
    runtime=FusionRuntime(cfg,camera_setup(cfg),tmp_path,StringIO())
    commands={name:(params,remaps) for _,name,params,remaps in runtime.commands}
    vins,_=commands['fw_vins_process.py']
    adapter,_=commands['vio_adapter.py']
    throttle,_=commands['vio_throttle.py']
    ukf,remaps=commands['fw_ukf_node']
    assert 'backend_frequency_hz' not in vins
    assert vins['config_file']==cfg['vins']['config_file']
    assert adapter['raw_topic']==cfg['vins']['odometry_topic']
    assert adapter['output_topic']==cfg['alignment']['output_topic']
    assert throttle['input_topic']==adapter['output_topic']
    assert throttle['output_topic']==cfg['vins']['ukf_input_topic']
    assert throttle['frequency_hz']==0. and throttle['source_frequency_hz']==16.
    assert ('/odometry/vio',throttle['output_topic']) in remaps
    assert ('/odometry/vio',adapter['output_topic']) not in remaps
    assert ukf['frequency']==cfg['ukf']['frequency']==20.
    assert runtime.close()['config_copied_or_modified'] is False
