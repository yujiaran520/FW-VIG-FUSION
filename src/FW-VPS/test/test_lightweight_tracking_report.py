"""Whole synthetic on/off report, missing-call accounting and corruption rejection."""
from dataclasses import asdict
import hashlib
import importlib
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from fw_vps.alignment import AlignmentOptions
from fw_vps.kernel import KernelOptions
from fw_vps.matching import Options
from fw_vps.onnx_matching import OnnxOptions
from fw_vps.parameters import matcher_parameters


def write(path,data):
    path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(data))


def test_report_real_calls_fallback_na_and_rejects_corruption(tmp_path,monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'experiments'))
    report=importlib.import_module('report_lightweight_tracking');study=importlib.import_module('run_lightweight_tracking')
    monkeypatch.setattr(report,'INPUTS',tmp_path)
    monkeypatch.setattr(report,'reference',lambda d,n,frames:
        {f['stamp_ns']:dict(xy=[0.,0.],valid=i!=59) for i,f in enumerate(frames)})
    settings=matcher_parameters({});camera=dict(camera_matrix=[100.,0.,10.,0.,100.,10.,0.,0.,1.])
    meta=dict(transform=[0.,.3,0.,0.,0.,-.3]);onnx=asdict(OnnxOptions())
    write(tmp_path/'protocol.json',dict(sequences={n:dict(height_m=10.) for n in report.SEQUENCES},
        camera=camera,matcher_parameters=settings,onnx_parameters=onnx))
    write(tmp_path/'active_map.json',meta)
    for name in report.SEQUENCES:
        folder=tmp_path/'inputs'/name;folder.mkdir(parents=True)
        image=folder/'synthetic.png';cv2.imwrite(str(image),np.zeros((20,20),np.uint8))
        sha=hashlib.sha256(image.read_bytes()).hexdigest()
        frames=[dict(file=str(image.relative_to(tmp_path)),sha256=sha,stamp_ns=(1000+i)*10**9,
            record_ns=(1000+i)*10**9+10,window=i//30) for i in range(60)]
        write(folder/'frames.json',frames)
        for arm,override in report.ARMS.items():
            for repetition in (0,1):
                out=tmp_path/'runs'/name/'onnx'/f'{arm}_r{repetition}'
                write(out/'session.json',dict(matcher=asdict(Options(expected_scale=10./100./.3)),map=meta,
                    kernel=asdict(KernelOptions()),alignment=asdict(AlignmentOptions()),
                    runtime_truth=False,vins_started=False,ukf_started=False,gui=False))
                write(out/'completion.json',dict(state='completed',frames=60))
                write(out/'onnx_settings.json',dict(onnx,**override));rows=[]
                for i,frame in enumerate(frames):
                    enabled=override['onnx_tracking_enabled'];attempted=enabled and i in (1,2);used=attempted and i==1
                    fallback=attempted and not used;accepted=name=='60_2' and i<10
                    stages={} if used else dict(lightglue=dict(calls=1,ms=150.))
                    if attempted:stages['lightweight_matcher']=dict(calls=1,ms=5.)
                    row=dict(stamp_ns=frame['stamp_ns'],record_ns=frame['record_ns'],fixed_index=i,
                        processing_ms=200.,result='accepted_ground_point' if accepted else 'too_few_matches',stages=stages,
                        alignment_attempts=[dict(actual_centre=[500.,500.],angle_deg=0.,size_px=300)],
                        reference_cache_hits=i,reference_cache_misses=i+1,query_cache_hits=i,query_cache_misses=i+1,
                        lightweight_tracking=dict(enabled=enabled,eligible=attempted,attempted=attempted,used=used,
                            fallback=fallback,ms=5. if attempted else 0.,reason='synthetic'))
                    if accepted:row['local_xy_m']=[2.,0.]
                    rows.append(row)
                (out/'diagnostics.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
        study.fixed_hypotheses(tmp_path,name)
        hypotheses=json.loads((tmp_path/(name+'_fixed_hypotheses.json')).read_text())['hypotheses']
        for arm,override in report.ARMS.items():
            stage='lightweight_matcher' if override['onnx_tracking_enabled'] else 'lightglue'
            for repetition in (0,1):
                out=tmp_path/'fixed_hypothesis'/name/f'{arm}_r{repetition}'
                write(out/'completion.json',dict(state='completed',pairs=10,onnx=dict(onnx,**override)))
                rows=[dict(fixed_index=h['fixed_index'],stamp_ns=frames[h['fixed_index']]['stamp_ns'],hypothesis=h,
                    repetition=repetition,arm=arm,processing_ms=200.,result='too_few_matches',
                    stages={} if h['fixed_index']==5 else {stage:dict(calls=1,ms=5. if stage=='lightweight_matcher' else 150.)}) for h in hypotheses]
                (out/'diagnostics.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    report.report(tmp_path)
    result=json.loads((tmp_path/'analysis/metrics.json').read_text())
    assert result['micro']['hybrid512']['common_pairs']==90
    assert result['micro']['hybrid512']['matcher_ms']['mean']==5.
    assert result['pooled']['hybrid512']['lightweight']['attempted']==20
    assert result['pooled']['hybrid512']['lightweight']['used']==10
    assert result['pooled']['hybrid512']['lightweight']['fallback']==10
    assert result['sequences']['40_2']['hybrid512']['thresholds_m']['10']['position_consistency_precision'] is None
    assert len(list((tmp_path/'analysis').glob('*.png')))==5
    assert len(list((tmp_path/'analysis').glob('*.pdf')))==5
    path=tmp_path/'fixed_hypothesis/60_2/hybrid512_r0/diagnostics.jsonl';original=path.read_text()
    data=[json.loads(l) for l in original.splitlines()];data[0]['hypothesis']['centre']=[999.,999.]
    path.write_text(''.join(json.dumps(r)+'\n' for r in data))
    with pytest.raises(ValueError,match='Unequal fixed'):report.load(tmp_path)
    path.write_text(original)
    path=tmp_path/'runs/60_2/onnx/hybrid512_r0/diagnostics.jsonl';original=path.read_text()
    data=[json.loads(l) for l in original.splitlines()];data[2]['stages'].pop('lightglue')
    path.write_text(''.join(json.dumps(r)+'\n' for r in data))
    with pytest.raises(ValueError,match='did not restore LG'):report.load(tmp_path)
    path.write_text(original)
    path=tmp_path/'runs/60_2/onnx/hybrid512_r0/session.json';data=json.loads(path.read_text())
    data['matcher']['min_inliers']=8;write(path,data)
    with pytest.raises(ValueError,match='Matcher gate'):report.load(tmp_path)
