"""Synthetic report/protocol regressions only; never run a flight or shut down."""
import importlib.util
import json
from pathlib import Path

import pytest


EXPERIMENTS = Path(__file__).resolve().parents[1] / 'experiments'


def module(name):
    spec = importlib.util.spec_from_file_location(name, EXPERIMENTS / (name + '.py'))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_protocol_uses_nominal_height_and_preserves_baseline_window(tmp_path,monkeypatch):
    import numpy as np
    import yaml
    study = module('run_multisequence')
    monkeypatch.setattr(study,'ROOT',tmp_path)
    for sequence in study.SEQUENCES:
        bag=tmp_path/'data/ROS2/FGI_Masala'/sequence;bag.mkdir(parents=True)
        (bag/'synthetic.db3').write_bytes(b'synthetic protocol fixture; not played')
        (bag/'metadata.yaml').write_text(yaml.safe_dump({'rosbag2_bagfile_information':{
            'starting_time':{'nanoseconds_since_epoch':10**18},'duration':{'nanoseconds':400*10**9},
            'relative_file_paths':['synthetic.db3']}}))
        truth=tmp_path/'data/ROS1/FGI_Masala'/(sequence+'.txt');truth.parent.mkdir(parents=True,exist_ok=True)
        data=np.zeros((401,8));data[:,0]=10**9+np.arange(401);data[:,1]=np.arange(401)*2
        data[20:381,3]=int(sequence.split('_')[0]);np.savetxt(truth,data)
        spec = study.sequence_protocol(sequence)
        assert spec['height_m'] == int(sequence.split('_')[0])
        assert spec['nominal_speed_m_s'] == int(sequence.split('_')[1])
        assert 0 <= spec['start_s'] < spec['end_s'] < spec['duration_s']
        assert len(spec['fixed_offsets_s']) == len(set(spec['fixed_offsets_s'])) == 60
        assert spec['horizontal_speed_p10_p50_p90_m_s'][1] > 0
        if sequence == '60_2':
            assert (spec['start_s'], spec['end_s']) == (40, 350)


def test_metrics_keep_no_confirmation_as_a_valid_negative_result():
    report = module('report_multisequence')
    spec = dict(origin_ns=10**18, start_s=40, end_s=350)
    data = [dict(result='too_few_inliers', stamp=10**9 + 40 + i, processing_ms=1200,
                 alignment_attempts=[dict(result='too_few_inliers')]) for i in range(3)]
    s = report.summarize(data, spec, [], 'live')
    assert s['confirmed'] == 0 and s['confirmation_fraction'] == 0
    assert s['first_confirmation_after_window_start_s'] == [None]
    assert s['max_no_confirmation_gap_s'] == 310
    assert s['over_1s_frames'] == 3 and s['compute_p95_ms'] == 1200
    assert s['receipt_callback_to_publish_p95_ms'] is None


@pytest.mark.parametrize('valid,shutdown', [(False, True), (True, False), (True, True)])
def test_shutdown_requires_verified_and_saved_success(tmp_path, monkeypatch, valid, shutdown):
    from types import SimpleNamespace
    study = module('run_multisequence')
    calls = []
    def command(args, **kwargs):
        assert json.loads((tmp_path/'completed.json').read_text())['state'] == 'completed_verified'
        assert json.loads((tmp_path/'verification.json').read_text())['state'] == 'verified'
        calls.append(args)
        return SimpleNamespace(returncode=0, stdout='', stderr='')
    monkeypatch.setattr(study.subprocess, 'run', command)
    monkeypatch.setattr(study.os, 'sync', lambda: None)
    verification = dict(state='verified' if valid else 'failed', full_replays=10,
                        paired_runs=15, paired_exposures=900, protected_inputs_unchanged=True)
    if valid:
        study.finalize(tmp_path, verification, shutdown)
        assert bool(calls) is shutdown
        if shutdown:
            assert calls[0][:3] == ['shutdown', '-h', '+1']
    else:
        with pytest.raises(ValueError, match='unverified'):
            study.finalize(tmp_path, verification, shutdown)
        assert not calls and not (tmp_path/'completed.json').exists()


def test_report_save_failure_never_requests_shutdown(tmp_path, monkeypatch):
    study = module('run_multisequence')
    calls = []
    def failed_save(*args, **kwargs):raise OSError('simulated full disk')
    monkeypatch.setattr(study, 'save', failed_save)
    monkeypatch.setattr(study.subprocess, 'run', lambda *args, **kwargs: calls.append(args))
    with pytest.raises(OSError):
        study.finalize(tmp_path, dict(state='verified', full_replays=10, paired_runs=15,
                       paired_exposures=900, protected_inputs_unchanged=True), True)
    assert not calls


def test_device_units_and_missing_resource_samples_are_explicit(tmp_path):
    study = module('run_multisequence')
    sources = {}
    for key, value in [('gpu_load_tenths_percent', '500'), ('board_voltage_mv', '12000'), ('board_current_ma', '1000')]:
        path = tmp_path / key
        path.write_text(value)
        sources[key] = str(path)
    assert study.telemetry(sources) == dict(gpu_busy_percent=50., board_power_w=12.)
    assert study.telemetry({}) == dict(gpu_busy_percent=None, board_power_w=None)
    report = module('report_multisequence')
    resources = [dict(monotonic_s=t, rss_mib=1., board_power_w=12.) for t in (10., 12.)]
    s = report.summarize([], dict(origin_ns=0, start_s=0, end_s=10), resources, 'live')
    assert s['sampled_board_energy_j'] == 24. and s['board_power_mean_w'] == 12.
    assert s['gpu_busy_p95_percent'] is None


def test_complete_synthetic_report_and_corruption_rejection(tmp_path):
    import cv2
    import numpy as np
    import hashlib
    report = module('report_multisequence')
    protocol = dict(sequences={})
    for sequence in report.SEQUENCES:
        truth = tmp_path / (sequence + '.txt')
        data = np.zeros((100, 8))
        data[:, 0] = np.arange(100) + 1000
        data[:, 1] = np.arange(100)
        np.savetxt(truth, data)
        spec = dict(origin_ns=1000 * 10**9, start_s=10, end_s=90,
                    height_m=int(sequence.split('_')[0]), nominal_speed_m_s=int(sequence.split('_')[1]),
                    truth_path=str(truth), relative_z_p10_p50_p90_m=[0, 0, 0],
                    horizontal_speed_p10_p50_p90_m_s=[1, 1, 1])
        protocol['sequences'][sequence] = spec
        inputs = tmp_path / 'inputs' / sequence
        inputs.mkdir(parents=True)
        png = inputs / 'synthetic.png'
        cv2.imwrite(str(png), np.zeros((20, 20), np.uint8))
        offsets = [*range(10, 40), *range(60, 90)]
        frames = [dict(file=str(png.relative_to(tmp_path)), sha256=hashlib.sha256(png.read_bytes()).hexdigest(),
                       stamp_ns=(1000+t)*10**9, window=i//30) for i, t in enumerate(offsets)]
        (inputs / 'frames.json').write_text(json.dumps(frames))
        for mode in ('live', 'paired'):
            for label in (('classical', 'onnx') if mode == 'live' else tuple(report.LABELS)):
                run = tmp_path / mode / sequence / label
                run.mkdir(parents=True)
                rows = [dict(stamp_ns=f['stamp_ns'], stamp=f['stamp_ns']/1e9,
                    result='too_few_inliers', processing_ms=100., search_strategy='orientation_scale_cache') for f in frames]
                (run / 'diagnostics.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
                (run / 'fixes.jsonl').write_text('')
                session = dict(parameters=dict(min_inliers=20, min_inlier_ratio=.3, confirmation_frames=2,
                    ground_sample_distance_m=.1), map=dict(sha256='synthetic'), gui=False,
                    gnss_replayed=False, vins_started=False, ukf_started=False, cache_disabled=False)
                (run / 'session.json').write_text(json.dumps(session))
                (run / 'completion.json').write_text(json.dumps(dict(state='completed', rows=60, published=0,
                    setup_s=1., wall_s=2., full_playback=(mode == 'live'))))
                (tmp_path / f'{mode}_{sequence}_{label}_resources.jsonl').write_text(json.dumps(dict(
                    rss_mib=50., cpu_one_core_percent=100.))+'\n')
    (tmp_path / 'protocol.json').write_text(json.dumps(protocol))
    report.report(tmp_path)
    verified = report.verify(tmp_path)
    assert verified['full_replays'] == 10 and verified['paired_exposures'] == 900
    assert len(verified['report_artifact_sha256']) == 15
    path = tmp_path / 'analysis/中文多序列对照报告.md'
    assert '非AGL' in path.read_text() and '不是正确定位率' in path.read_text()
    # Metrics must be recomputed from evidence, not accepted merely because present.
    path = tmp_path / 'analysis/metrics.json'
    payload = json.loads(path.read_text())
    payload['metrics']['live']['60_2']['onnx']['confirmed'] = 999
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match='recomputed evidence'):
        report.verify(tmp_path)
