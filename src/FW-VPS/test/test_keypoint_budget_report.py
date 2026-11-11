"""Synthetic report/corruption smoke; no models, real maps, or localization replay."""
import hashlib
import importlib
import json
from pathlib import Path

import cv2
import numpy as np
import pytest


def write(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(data))


def test_five_arm_report_keeps_na_and_uses_only_common_actual_lg_calls(tmp_path,monkeypatch):
    experiments=Path(__file__).resolve().parents[1]/'experiments'
    monkeypatch.syspath_prepend(str(experiments))
    report=importlib.import_module('report_keypoint_budget')
    study=importlib.import_module('run_keypoint_budget')
    monkeypatch.setattr(report,'INPUTS',tmp_path)
    monkeypatch.setattr(report,'reference',lambda d,n,frames:
        {f['stamp_ns']:dict(xy=[0.,0.],valid=i!=59) for i,f in enumerate(frames)})
    write(tmp_path/'protocol.json',dict(sequences={n:{} for n in report.SEQUENCES}))
    for name in report.SEQUENCES:
        folder=tmp_path/'inputs'/name;folder.mkdir(parents=True)
        image=folder/'synthetic.png';cv2.imwrite(str(image),np.zeros((20,20),np.uint8))
        sha=hashlib.sha256(image.read_bytes()).hexdigest()
        frames=[dict(file=str(image.relative_to(tmp_path)),sha256=sha,stamp_ns=(1000+i)*10**9,window=i//30) for i in range(60)]
        write(folder/'frames.json',frames)
        for arm,override in report.ARMS.items():
            for repetition in (0,1):
                out=tmp_path/'runs'/name/'onnx'/f'{arm}_r{repetition}'
                write(out/'session.json',dict(matcher=dict(min_inliers=20,min_inlier_ratio=.3)))
                write(out/'completion.json',dict(state='completed',frames=60))
                write(out/'onnx_settings.json',dict(override,onnx_match_threshold=.5,onnx_selection_pool_size=1024,
                    onnx_grid_rows=6,onnx_grid_cols=8))
                rows=[]
                for index,frame in enumerate(frames):
                    accepted=name=='60_2' and index<10
                    row=dict(stamp_ns=frame['stamp_ns'],processing_ms=200.,
                        result='accepted_ground_point' if accepted else 'too_few_matches',
                        stages={'lightglue':{'calls':1,'ms':150.}},
                        alignment_attempts=[dict(actual_centre=[500.,500.],angle_deg=0.,size_px=300)],
                        reference_cache_hits=index,reference_cache_misses=index+1,
                        query_cache_hits=index,query_cache_misses=index+1)
                    if accepted:row['local_xy_m']=[2.,0.]
                    rows.append(row)
                (out/'diagnostics.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
        study.freeze_fixed_hypotheses(tmp_path,name)
        fixed=json.loads((tmp_path/(name+'_fixed_hypotheses.json')).read_text())['hypotheses']
        for arm,override in report.ARMS.items():
            budget=override['onnx_max_keypoints']
            for repetition in (0,1):
                out=tmp_path/'fixed_hypothesis'/name/f'{arm}_r{repetition}'
                write(out/'completion.json',dict(state='completed'))
                rows=[]
                for hypothesis in fixed:
                    index=hypothesis['fixed_index']
                    row=dict(fixed_index=index,repetition=repetition,hypothesis=hypothesis,
                        processing_ms=200.,stages={} if index==5 else {'lightglue':{'calls':1,'ms':150.}},
                        query_feature_count=budget,reference_feature_count=budget,
                        query_occupied_grid_cells=48,reference_occupied_grid_cells=48,
                        query_effective_cells=48.,reference_effective_cells=48.,result='too_few_matches')
                    if name=='60_2' and index==15 and repetition==0:
                        pts=np.column_stack([(np.arange(budget)%32)/32*611,
                            (np.arange(budget)//32)/np.ceil(budget/32)*511])
                        row.update(query_points=pts.tolist(),query_shape=[512,612])
                    rows.append(row)
                (out/'diagnostics.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    report.report(tmp_path)
    metrics=json.loads((tmp_path/'analysis/metrics.json').read_text())
    assert metrics['micro']['grid512']['common_pairs']==90
    assert metrics['micro']['score1024']['common_single_call_ms']['mean']==150.
    assert metrics['sequences']['40_2']['grid512']['thresholds_m']['10']['position_consistency_precision'] is None
    assert len(list((tmp_path/'analysis').glob('*.png')))==5
    assert len(list((tmp_path/'analysis').glob('*.pdf')))==5
    bad=tmp_path/'fixed_hypothesis/60_2/grid512_r0/diagnostics.jsonl'
    rows=[json.loads(l) for l in bad.read_text().splitlines()]
    rows[0]['hypothesis']['centre']=[999.,999.]
    bad.write_text(''.join(json.dumps(r)+'\n' for r in rows))
    with pytest.raises(ValueError,match='Hypotheses differ'):
        report.load(tmp_path)
