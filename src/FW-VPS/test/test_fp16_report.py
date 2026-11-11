"""Synthetic four-arm report and exact-descriptor corruption/missing-call checks."""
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


def test_empty_agreement_is_na_and_real_common_scores(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'experiments'))
    report=importlib.import_module('report_fp16')
    assert report.agreement(dict(pairs=[],scores=[]),dict(pairs=[],scores=[]))['jaccard'] is None
    result=report.agreement(dict(pairs=[[0,1],[1,2]],scores=[.8,.9]),dict(pairs=[[0,1],[3,4]],scores=[.7,.9]))
    assert result['jaccard']==1/3 and result['common_score_rmse']==pytest.approx(.1)


def test_fp16_report_and_frozen_descriptor_identity(tmp_path,monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'experiments'))
    report=importlib.import_module('report_fp16');study=importlib.import_module('run_fp16');monkeypatch.setattr(report,'INPUTS',tmp_path)
    monkeypatch.setattr(report,'reference',lambda d,n,frames:
        {f['stamp_ns']:dict(xy=[0.,0.],valid=i!=59) for i,f in enumerate(frames)})
    models={k:dict(path=str(tmp_path/(k+'.onnx')),sha256='synthetic') for k in ('sp32','sp16','lg32','lg16')}
    write(tmp_path/'models.json',models)
    settings=matcher_parameters({});onnx=asdict(OnnxOptions());meta=dict(transform=[0.,.3,0.,0.,0.,-.3])
    write(tmp_path/'protocol.json',dict(sequences={n:dict(height_m=10.) for n in report.SEQUENCES},
        matcher_parameters=settings,onnx_parameters=onnx,camera=dict(camera_matrix=[100.,0.,10.,0.,100.,10.,0.,0.,1.])))
    write(tmp_path/'active_map.json',meta)
    for name in report.SEQUENCES:
        folder=tmp_path/'inputs'/name;folder.mkdir(parents=True);image=folder/'synthetic.png'
        cv2.imwrite(str(image),np.zeros((20,20),np.uint8));sha=hashlib.sha256(image.read_bytes()).hexdigest()
        frames=[dict(file=str(image.relative_to(tmp_path)),sha256=sha,stamp_ns=(1000+i)*10**9,
            record_ns=(1000+i)*10**9+10,window=i//30) for i in range(60)];write(folder/'frames.json',frames)
        for arm in report.ARMS:
            for repetition in (0,1):
                out=tmp_path/'runs'/name/'onnx'/f'{arm}_r{repetition}'
                write(out/'session.json',dict(map=meta,matcher=asdict(Options(expected_scale=10./100./.3)),
                    kernel=asdict(KernelOptions()),alignment=asdict(AlignmentOptions()),
                    runtime_truth=False,vins_started=False,ukf_started=False,gui=False))
                write(out/'completion.json',dict(state='completed',frames=60));write(out/'onnx_settings.json',dict(onnx,**study.overrides(tmp_path,arm)))
                data=[]
                for index,frame in enumerate(frames):
                    ok=name=='60_2' and index<10
                    row=dict(stamp_ns=frame['stamp_ns'],record_ns=frame['record_ns'],processing_ms=200.,
                        result='accepted_ground_point' if ok else 'too_few_matches',stages=dict(lightglue=dict(calls=1,ms=80.)),
                        alignment_attempts=[dict(actual_centre=[500.,500.],angle_deg=0.,size_px=300)],
                        reference_cache_hits=index,reference_cache_misses=index+1,query_cache_hits=index,query_cache_misses=index+1,
                        lightweight_tracking=dict(enabled=False,attempted=False))
                    if ok:row['local_xy_m']=[2.,0.]
                    data.append(row)
                (out/'diagnostics.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in data))
        study.hypotheses(tmp_path,name);fixed=json.loads((tmp_path/(name+'_fixed_hypotheses.json')).read_text())['hypotheses']
        for arm in report.ARMS:
            for repetition in (0,1):
                out=tmp_path/'fixed_hypothesis'/name/f'{arm}_r{repetition}'
                write(out/'completion.json',dict(state='completed',pairs=10,onnx=dict(onnx,**study.overrides(tmp_path,arm))))
                data=[]
                for h in fixed:
                    row=dict(fixed_index=h['fixed_index'],stamp_ns=frames[h['fixed_index']]['stamp_ns'],hypothesis=h,
                        arm=arm,repetition=repetition,processing_ms=150.,stages={} if h['fixed_index']==5 else dict(lightglue=dict(calls=1,ms=80.)),
                        query_features=512,reference_features=512,result='too_few_matches')
                    if name=='60_2' and h['fixed_index']==15 and repetition==0:row.update(query_points=[[10.,10.],[20.,20.]],query_shape=[100,100])
                    data.append(row)
                (out/'diagnostics.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in data))
        for h in fixed:
            index=h['fixed_index'];available=index!=5
            entry=dict(available=available,stamp_ns=frames[index]['stamp_ns'],hypothesis=h,source_arm='fp32_r0')
            if available:
                binary=tmp_path/'fixed_descriptors'/name/(str(index)+'.npz');binary.parent.mkdir(parents=True,exist_ok=True)
                np.savez(binary,p0=np.zeros((2,2),np.float32),p1=np.zeros((2,2),np.float32),d0=np.zeros((2,256),np.float32),d1=np.zeros((2,256),np.float32))
                entry.update(path=str(binary),sha256=hashlib.sha256(binary.read_bytes()).hexdigest(),n0=2,n1=2)
            write(tmp_path/'fixed_descriptors'/name/(str(index)+'.json'),entry)
        for arm in ('fp32','lg16'):
            for repetition in (0,1):
                out=tmp_path/'same_descriptors'/name/f'{arm}_r{repetition}'
                write(out/'completion.json',dict(state='completed',pairs=10,onnx=dict(onnx,**study.overrides(tmp_path,arm))))
                data=[]
                for h in fixed:
                    index=h['fixed_index'];entry=json.loads((tmp_path/'fixed_descriptors'/name/(str(index)+'.json')).read_text());valid=entry['available']
                    data.append(dict(fixed_index=index,stamp_ns=frames[index]['stamp_ns'],arm=arm,repetition=repetition,
                        descriptor_sha256=entry.get('sha256'),actual_calls=int(valid),ms=(50. if arm=='lg16' else 80.) if valid else None,
                        pairs=[[0,0]] if valid else [],scores=[.8] if valid else []))
                (out/'diagnostics.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in data))
    report.report(tmp_path);m=json.loads((tmp_path/'analysis/metrics.json').read_text())
    assert m['micro']['both16']['common_pairs']==90 and m['same_descriptors']['common_pairs']==90
    assert m['same_descriptors']['arms']['lg16']['mean']==50.
    assert m['sequences']['40_2']['both16']['thresholds_m']['10']['position_consistency_precision'] is None
    assert len(list((tmp_path/'analysis').glob('*.png')))==5 and len(list((tmp_path/'analysis').glob('*.pdf')))==5
    p=tmp_path/'same_descriptors/60_2/lg16_r0/diagnostics.jsonl';original=p.read_text()
    data=[json.loads(l) for l in original.splitlines()];data[1]['descriptor_sha256']='corrupted'
    p.write_text(''.join(json.dumps(r)+'\n' for r in data))
    with pytest.raises(ValueError,match='descriptor identity'):report.load(tmp_path)
    p.write_text(original)
    data=[json.loads(l) for l in original.splitlines()];data[0]['ms']=0.
    p.write_text(''.join(json.dumps(r)+'\n' for r in data))
    with pytest.raises(ValueError,match='Missing call counted'):report.load(tmp_path)
