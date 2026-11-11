"""Synthetic complete 30-run report, missing fusion and frozen-control corruption."""
import copy
from dataclasses import asdict
import hashlib
import importlib
import json
from pathlib import Path

import numpy as np
import pytest

from fw_vps.onnx_matching import OnnxOptions,onnx_parameters
from fw_vps.parameters import matcher_parameters


def write(p,v):
    p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(v))


def test_whole_report_keeps_failed_fusion_and_checks_configuration(tmp_path,monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'experiments'))
    report=importlib.import_module('report_fusion_keypoint_budget');run=importlib.import_module('run_fusion_keypoint_budget')
    fm=importlib.import_module('fusion_metrics')
    base=dict(vps=dict(backend='classical',onnx=asdict(OnnxOptions()),common=dict(prediction=dict(enabled=False))),
        experiment={},geometry=dict(height_m=60.),ukf=dict(measurement_delay_s=1.))
    monkeypatch.setattr(report,'master_configuration',lambda:copy.deepcopy(base))
    monkeypatch.setattr(report,'anchored_truth',lambda truth,anchor,reference:truth)
    camera=dict(input_topic='/original/left',imu_topic='/original/imu');t=np.arange(0.,20.,.1)
    truth=np.column_stack([t,t,np.zeros(len(t))]);truth_path=tmp_path/'truth.txt';np.savetxt(truth_path,truth)
    anchors=tmp_path/'anchors.json';write(anchors,dict(sequences={n:dict(anchor={}) for n in run.SEQUENCES}))
    map_path=tmp_path/'synthetic_map';map_path.write_bytes(b'synthetic no map inference')
    reference=dict(path=str(map_path),sha256=hashlib.sha256(map_path.read_bytes()).hexdigest())
    write(tmp_path/'active_map.json',reference)
    specs={n:dict(sequence=n,bag='/synthetic/'+n,origin_ns=0,start_s=0.,end_s=20.,height_m=60.,
        nominal_speed_m_s=2.,duration_s=20.,truth_path=str(truth_path)) for n in run.SEQUENCES}
    write(tmp_path/'study_protocol.json',dict(sequences=specs,anchor_source=str(anchors)))
    fixtures={};progress=[]
    for n in run.SEQUENCES:
        for b in run.BUDGETS:
            for rep in range(2):
                path=tmp_path/'runs'/n/f'score{b}_r{rep}';cfg=run.configuration(base,specs[n],str(map_path),b)
                item=dict(sequence=n,budget=b,repetition=rep)
                write(path/'protocol.json',dict(configuration=cfg,sequence={k:v for k,v in specs[n].items() if k!='truth_path'},
                    camera=camera,map=reference,study_arm=item,truth_used_by_runtime=False,network_in_worker=False))
                write(path/'runtime_completion.json',dict(state='completed',full_bag=True,player_exit_code=0,rviz=False,gui=False,gnss_replayed=False,truth_used_by_runtime=False))
                write(path/'playback_command.json',['ros2','bag','play','/synthetic','--rate','1.0','--topics',camera['input_topic'],camera['imu_topic']])
                effective=dict(matcher_parameters(cfg['vps']),**onnx_parameters(cfg['vps']),prediction_enabled=False)
                write(path/'effective_vps_parameters.json',effective)
                write(path/'fusion_runtime.json',dict(config_copied_or_modified=False,vins_native_backend_frequency_hz=16))
                progress.append(dict(item,exit_code=0,runtime_completed=True))
                fused_ok=n!='60_4' and not (n=='80_2' and b==512 and rep==1) and not (n=='60_3' and b==768 and rep==1)
                v=truth+[0.,3.,0.];f=truth+[0.,{1024:2.,768:1.,512:2.5}[b],0.]
                measured=np.column_stack([np.arange(1.,20.),np.arange(1.,20.)+{1024:2.,768:1.,512:2.5}[b],np.zeros(19)])
                arrays=dict(raw=v,vio=v if fused_ok else np.empty((0,3)),fused=f if fused_ok else np.empty((0,3)),
                    ground=measured,vps=measured if fused_ok else np.empty((0,3)))
                metric,series=fm.accuracy(arrays['vio'],arrays['fused'],truth,0.,20.)
                ms={1024:650.,768:540.,512:350.}[b]+rep*10
                attempts=[dict(stamp=float(i),processing_ms=ms,result='accepted_ground_point',observed_monotonic_s=float(i),
                    query_pixels_sha256='same-'+str(i),stages=dict(lightglue=dict(calls=2,ms=ms*.7))) for i in range(1,20)]
                diagnostics=[dict(source='ukf',measurement_type=2,result='accepted',stamp=float(i)) for i in range(2,20)] if fused_ok else []
                timing=dict(vps_processing_ms=fm.stats([ms]*len(attempts)),effective_clock_rate=1.,
                    output_age_s=dict(raw=fm.stats([.02]),ground=fm.stats([.6]),vps=fm.stats([.7]) if fused_ok else None,fused=fm.stats([1.1]) if fused_ok else None),
                    cpu_one_core_percent=fm.stats([250.]),gpu_busy_percent=fm.stats([60.]),process_tree_peak_rss_mib=1500.)
                summary=dict(sequence=n,runtime_completed=True,fusion_effective=fused_ok,locked=fused_ok,
                    accuracy=metric,raw_vins_shape_ate=dict(rmse_m=1.),timing=timing,
                    lock_latency_from_cruise_start_s=3. if fused_ok else None,lock_bag_s=3. if fused_ok else None,
                    trajectory_rows=dict(ground=19,vps=19 if fused_ok else 0,fused=200 if fused_ok else 0),
                    vps_attempts=19,vps_results=dict(accepted_ground_point=19),vps_updates_accepted=18 if fused_ok else 0,
                    vps_late_rejected=0,vps_innovation_rejected=0,ukf_events=[dict(measurement_type=2,result='accepted',count=18)] if fused_ok else [],
                    soft_1x_pipeline_supported=True,soft_1x_fusion_supported=True if fused_ok else None)
                payload=dict(arrays=arrays,local_truth=truth,series=series,shape_series=None,attempts=attempts,
                    diagnostics=diagnostics,origin=0.,start=0.,end=20.)
                fixtures[str(path)]=(summary,payload)
    write(tmp_path/'progress.json',progress)
    monkeypatch.setattr(report,'analyze',lambda path,spec,anchor:copy.deepcopy(fixtures[str(path)]))
    report.report(tmp_path)
    result=json.loads((tmp_path/'analysis/metrics.json').read_text())
    assert result['planned_full_replays']==30
    assert result['sequence_pooled']['60_4']['512']['fusion_effective']==0
    assert result['sequence_pooled']['60_4']['512']['accuracy_successful_only'] is None
    assert result['common_epoch_comparisons']['80_2']['1']['1024_vs_512']['arms'] is None
    paired=report.paired_pool(result['common_epoch_comparisons'],'80_2','1024_vs_512',(1024,512))
    assert paired['included_repetitions']==1
    assert paired['arms']['1024']['fused_rmse_m']==pytest.approx(2.)
    assert paired['arms']['512']['fused_rmse_m']==pytest.approx(2.5)
    assert len(list((tmp_path/'analysis').glob('*.png')))==12
    assert len(list((tmp_path/'analysis').glob('*.pdf')))==12
    assert len((tmp_path/'analysis/三点数五序列完整回放指标.csv').read_text(encoding='utf-8-sig').splitlines())==31
    path=tmp_path/'runs/60_2/score768_r0/effective_vps_parameters.json';data=json.loads(path.read_text())
    data['min_inliers']=8;write(path,data)
    with pytest.raises(ValueError,match='gates changed'):report.load(tmp_path)
