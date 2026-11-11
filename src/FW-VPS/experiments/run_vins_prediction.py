#!/usr/bin/env python3
"""Five-sequence OFF/ON causal recorded-VINS paired study, no runtime truth."""
import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from run_strategy_revision import ROOT, INPUTS, SEQUENCES, digest, save, utc


SCRIPT = Path(__file__).resolve()
VINS_SOURCE = ROOT/'results/FGI_Masala/fusion_multisequence/20261104_v03_onnx_default_v1'
DEFAULT_MAP = ROOT/'results/FGI_Masala/vps_strategy_revision/20261104_tiered_tiles_v2/active_map.json'


def worker(directory, sequence, backend, variant, repetition):
    from run_strategy_revision import worker as paired_worker
    protocol = json.loads((directory/'protocol.json').read_text())
    paired_worker(directory, sequence, backend, variant, repetition,
        prediction_enabled=variant == 'after', vins_path=protocol['vins_sources'][sequence]['path'])


def check(directory):
    from run_strategy_revision import check_inputs
    check_inputs(directory)
    protocol = json.loads((directory/'protocol.json').read_text())
    if any(digest(v['path']) != v['sha256'] for v in protocol['vins_sources'].values()):
        raise ValueError('Protected real VINS trace changed')
    original = json.loads((directory/'provenance/original_sha256.json').read_text())
    if any(digest(directory/p) != h for p,h in original.items()):
        raise ValueError('Pre-feature source snapshot changed')
    if digest(ROOT/'src/fw_vig_fusion/config/fgi_vig_fusion.yaml') != protocol['master_sha256_after_authorized_option_addition']:
        raise ValueError('Master configuration changed during study')


def supervise(directory, map_manifest):
    from fw_vig_fusion.configuration import load_config, camera_setup
    from fw_vps.prediction import PredictionOptions, prediction_settings
    from fw_map.map_provider import validate_local_map
    from run_strategy_revision import matcher_parameters
    from run_multisequence import telemetry, telemetry_sources
    cfg = load_config(ROOT/'src/fw_vig_fusion/config/fgi_vig_fusion.yaml')
    token = cfg['vps']['map']['mapbox'].get('access_token', '')
    try:
        if shutil.disk_usage(ROOT).free < 4*1024**3:
            raise OSError('Below 4GiB reserve')
        map_info = json.loads(Path(map_manifest).read_text())
        validate_local_map(map_info['path'])
        if digest(map_info['path']) != map_info['sha256']:
            raise ValueError('Authorized map changed')
        if time.time()+3600 >= map_info['expires_unix_s']:
            raise RuntimeError('Valid map lifetime insufficient; request refresh approval, do not alter expiry')
        save(directory/'active_map.json', map_info)
        # Keep the pre-feature source as provenance/original; both OFF/ON arms use
        # identical new code, differing only in the explicit enabled boolean.
        (directory/'provenance/before').rename(directory/'provenance/original')
        original = json.loads((directory/'provenance/before_sha256.json').read_text())
        (directory/'provenance/before_sha256.json').rename(directory/'provenance/pre_feature_manifest_original_paths.json')
        save(directory/'provenance/original_sha256.json',
            {p.replace('provenance/before/','provenance/original/',1): h for p,h in original.items()})
        for variant in ('before', 'after'):
            folder = directory/'provenance'/variant/'fw_vps'
            folder.mkdir(parents=True, exist_ok=False)
            for path in (ROOT/'src/FW-VPS/src/fw_vps').glob('*.py'):
                shutil.copy2(path, folder/path.name)
            hashes = {str(p.relative_to(directory)): digest(p) for p in folder.glob('*.py')}
            save(directory/'provenance'/(variant+'_sha256.json'), hashes)
        old = json.loads((INPUTS/'protocol.json').read_text())
        prediction = asdict(PredictionOptions(**prediction_settings(cfg['vps'])))
        sources = {n: dict(path=str(VINS_SOURCE/'runs'/n/'trajectories/vio.csv'),
            sha256=digest(VINS_SOURCE/'runs'/n/'trajectories/vio.csv')) for n in SEQUENCES}
        source_config = json.loads((VINS_SOURCE/'runs/60_2/protocol.json').read_text())['configuration']
        save(directory/'protocol.json', dict(created_utc=utc(), sequences=old['sequences'],
            camera=camera_setup(cfg), matcher_parameters=matcher_parameters(cfg['vps']),
            onnx_parameters=cfg['vps']['onnx'], prediction_options=prediction,
            vins_sources=sources, vins_velocity_variance_m2_s2=source_config['alignment']['velocity_variance_m2_s2'],
            master_sha256_after_authorized_option_addition=digest(ROOT/'src/fw_vig_fusion/config/fgi_vig_fusion.yaml'),
            model_sha256={str(p): digest(p) for k,p in cfg['vps']['onnx'].items() if k.endswith('_path')},
            input_root=str(INPUTS), repetitions=2, variant_meaning=dict(before='prediction OFF', after='prediction ON'),
            causal_rule='Deliver real VINS only when receipt_ros_s AND acquisition epoch <= tested camera epoch',
            map_rule='Existing valid explicitly authorized same-region map; no refresh/download or expiry rewrite',
            runtime_truth=False, vins_concurrent=False, archived_vins_dependency=True,
            note='Recorded map-aligned VINS was aligned using historical VPS, not truth; only relative displacement/yaw used. Both arms receive identical causal trace. No current closed-loop/end-to-end claim.',
            shutdown_requested=False, new_dataset_downloaded=False))
        for path in (SCRIPT, SCRIPT.with_name('run_strategy_revision.py'),
                     SCRIPT.with_name('report_vins_prediction.py'), SCRIPT.with_name('report_strategy_revision.py')):
            shutil.copy2(path, directory/'provenance'/path.name)
        for path in (ROOT/'src/FW-VPS/test').glob('test_vins_prediction*.py'):
            shutil.copy2(path, directory/'provenance'/path.name)
        shutil.copy2(ROOT/'log/vps-vins-prediction-regression-20261104.log', directory/'provenance/regression.log')
        check(directory)
        sources_sysfs = telemetry_sources()
        total = 0
        for seq_index, sequence in enumerate(SEQUENCES):
            for repetition in range(2):
                order = ('classical', 'onnx') if (seq_index+repetition) % 2 == 0 else ('onnx', 'classical')
                variants = ('before', 'after') if (seq_index+repetition) % 2 == 0 else ('after', 'before')
                for backend in order:
                    for variant in variants:
                        validate_local_map(map_info['path'])
                        if time.time()+300 >= map_info['expires_unix_s']:
                            raise RuntimeError('Map expiry cannot cover next paired session')
                        label = f'{sequence}_{backend}_{variant}_r{repetition}'
                        print('START', label, utc(), flush=True)
                        env = dict(os.environ, TMPDIR='/tmp/opencode', MPLBACKEND='Agg', PYTHONUNBUFFERED='1')
                        for name in ('DISPLAY','WAYLAND_DISPLAY','MAPBOX_ACCESS_TOKEN','MAPBOX_API_KEY'):
                            env.pop(name, None)
                        with (directory/(label+'.log')).open('x') as log:
                            child = subprocess.Popen([sys.executable,str(SCRIPT),'--directory',str(directory),'--worker',
                                '--sequence',sequence,'--backend',backend,'--variant',variant,'--repetition',str(repetition)],
                                env=env,stdout=log,stderr=subprocess.STDOUT)
                            deadline = time.monotonic()+300
                            resources = []
                            try:
                                while child.poll() is None:
                                    if time.monotonic() > deadline:
                                        raise TimeoutError('Independent worker deadline exceeded')
                                    if shutil.disk_usage(ROOT).free < 4*1024**3:
                                        raise OSError('Below 4GiB reserve')
                                    resources.append(dict(monotonic_s=time.monotonic(), **telemetry(sources_sysfs)))
                                    time.sleep(.5)
                                if child.returncode:
                                    raise RuntimeError('Worker failed: '+label)
                            finally:
                                if child.poll() is None:
                                    child.terminate()
                                    try: child.wait(timeout=20)
                                    except subprocess.TimeoutExpired:
                                        child.kill(); child.wait()
                        save(directory/(label+'_resources.json'), resources)
                        total += 1
                        print('FINISH', label, f'{total}/40', utc(), flush=True)
        check(directory)
        from report_vins_prediction import report
        report(directory)
        if token and any(token.encode() in p.read_bytes() for p in directory.rglob('*')
                         if p.is_file() and p.suffix in ('.json','.jsonl','.log','.py','.md')):
            raise ValueError('Private credential copied to study evidence')
        check(directory)
        save(directory/'verification.json', dict(state='verified', sessions=total, exposures=2400,
            source_vins_preserved=True, same_inputs_and_causal_delivery_verified=True,
            protected_inputs_unchanged=True, master_prediction_default_off=True,
            artifacts={str(p.relative_to(directory)):digest(p) for p in (directory/'analysis').iterdir() if p.is_file()},
            utc=utc(), no_new_downloads=True, shutdown_requested=False))
        save(directory/'completed.json', dict(state='completed_verified', utc=utc(),
            report='analysis/中文VINS预测辅助搜索开关对照报告.md', sessions=total, shutdown_requested=False))
        os.sync(); print('COMPLETE', directory, utc(), flush=True)
    except BaseException as error:
        message = str(error).replace(token,'[REDACTED]') if token else str(error)
        save(directory/'failure.json',dict(error_type=type(error).__name__, error=message, utc=utc()))
        print('FAILED', type(error).__name__, message, flush=True)
        raise SystemExit(1)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory',required=True,type=Path)
    parser.add_argument('--map-manifest',type=Path,default=DEFAULT_MAP)
    parser.add_argument('--worker',action='store_true')
    parser.add_argument('--sequence',choices=SEQUENCES)
    parser.add_argument('--backend',choices=('classical','onnx'))
    parser.add_argument('--variant',choices=('before','after'))
    parser.add_argument('--repetition',type=int,choices=(0,1),default=0)
    args = parser.parse_args()
    if args.worker:
        worker(args.directory.resolve(),args.sequence,args.backend,args.variant,args.repetition)
    else:
        supervise(args.directory.resolve(),args.map_manifest)
