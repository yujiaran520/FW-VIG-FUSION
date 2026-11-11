#!/usr/bin/env python3
"""40s original-CDR prefix live smoke, isolated from all scored full-bag runs."""
import argparse
import csv
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from run_fusion_keypoint_budget import ROOT,SCRIPT,configuration,controls,digest,save


def smoke(directory):
    from fw_vig_fusion.configuration import load_config,camera_setup
    from fw_vig_fusion.bag_storage import readable_sqlite
    from fw_vig_fusion.runtime import stop
    import rosbag2_py
    from run_fusion_multisequence import sequence_specs
    from report_fusion_keypoint_budget import verify_run
    cfg=load_config(ROOT/'src/fw_vig_fusion/config/fgi_vig_fusion.yaml');controls(cfg);camera=camera_setup(cfg)
    spec=sequence_specs()['60_2'];reference=json.loads((directory/'active_map.json').read_text())
    destination=directory/'provenance/live_smoke';destination.mkdir(parents=True,exist_ok=False)
    with tempfile.TemporaryDirectory(prefix='fusion-budget-prefix-',dir='/tmp/opencode') as temporary:
        root=Path(temporary);bag=root/'original_prefix';counts={};last_record=None
        writer=rosbag2_py.SequentialWriter()
        writer.open(rosbag2_py.StorageOptions(uri=str(bag),storage_id='sqlite3'),rosbag2_py.ConverterOptions('cdr','cdr'))
        source=Path(spec['storage_files'][0]);boundary=spec['origin_ns']+40*10**9
        with readable_sqlite(source) as db:
            topics={}
            for topic_id,name,kind,serialization,qos in db.execute('SELECT id,name,type,serialization_format,offered_qos_profiles FROM topics'):
                if name in (camera['input_topic'],camera['imu_topic']):
                    topics[topic_id]=name
                    writer.create_topic(rosbag2_py.TopicMetadata(name=name,type=kind,serialization_format=serialization,offered_qos_profiles=qos))
            if set(topics.values())!={camera['input_topic'],camera['imu_topic']}:raise ValueError('Original smoke source topics missing')
            placeholders=','.join('?' for _ in topics)
            query=f'SELECT topic_id,timestamp,data FROM messages WHERE topic_id IN ({placeholders}) AND timestamp<=? ORDER BY timestamp,id'
            for topic_id,stamp,data in db.execute(query,[*topics,boundary]):
                # Copy serialized bytes and recorded timestamp, without decoding or editing sensors.
                writer.write(topics[topic_id],bytes(data),stamp);counts[topics[topic_id]]=counts.get(topics[topic_id],0)+1;last_record=stamp
        del writer
        if last_record is None or last_record<boundary-3*10**9:raise ValueError('Incomplete original prefix')
        short=dict(spec,bag=str(bag),duration_s=40.,start_s=5.,end_s=35.)
        run=root/'run';run.mkdir();effective=configuration(cfg,short,reference['path'],768)
        save(run/'protocol.json',dict(configuration=effective,camera=camera,sequence={k:v for k,v in short.items() if k!='truth_path'},
            map=reference,study_arm=dict(sequence='60_2',budget=768,repetition=0),truth_used_by_runtime=False,network_in_worker=False))
        env=dict(os.environ,ROS_DOMAIN_ID='229',ROS_LOCALHOST_ONLY='1',TMPDIR='/tmp/opencode',MPLBACKEND='Agg',PYTHONUNBUFFERED='1')
        for key in ('DISPLAY','WAYLAND_DISPLAY','MAPBOX_ACCESS_TOKEN','MAPBOX_API_KEY'):env.pop(key,None)
        with (run/'worker.log').open('x') as log:
            child=subprocess.Popen([sys.executable,str(SCRIPT),'--directory',str(run),'--worker'],env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            try:code=child.wait(timeout=240)
            except subprocess.TimeoutExpired:code=124
            finally:stop(child)
        # Preserve all diagnostics even when smoke fails; original sensor prefix is temporary.
        shutil.copytree(run,destination/'run')
        if code:raise RuntimeError('Live smoke worker failed; see provenance/live_smoke/run/worker.log')
        verify_run(run,cfg,short,reference,768,0)
        attempts=[json.loads(line) for line in (run/'vps_attempts.jsonl').read_text().splitlines()]
        if not attempts or not any(r['stages'].get('lightglue',{}).get('calls',0) for r in attempts):raise ValueError('No actual GPU matcher calls in live smoke')
        for filename in ('raw','ground','vps','fused'):
            with (run/'trajectories'/(filename+'.csv')).open() as stream:counts[filename+'_trajectory_rows']=sum(1 for _ in csv.DictReader(stream))
        if not counts['raw_trajectory_rows']:raise ValueError('Native VINS did not produce odometry in smoke')
        save(destination/'smoke_manifest.json',dict(state='passed',scope='40s original CDR prefix only; NOT a full original study replay',
            source_compressed_path=str(source),source_unchanged=True,serialized_messages_copied_without_changes=True,
            original_record_timestamps_preserved=True,no_truth_read=True,point_budget=768,
            input_and_output_counts=counts,vps_attempts=len(attempts),
            note='Worker full_bag refers to its complete derived 40s fixture; this smoke is excluded from all 30 full-run metrics; temporary fixture removed',
            descriptor_or_geometry_gates_retuned=False,shared_map_sha256=digest(reference['path'])))
    print('PASS: 40s untouched original-CDR live prefix, native CUDA mono+IMU VINS, ONNX VPS stages, default UKF, recorder and clock; no truth; smoke excluded from study metrics.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--directory',type=Path,required=True);args=p.parse_args();smoke(args.directory.resolve())
