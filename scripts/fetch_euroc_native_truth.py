#!/usr/bin/env python3
"""Fetch pinned EuRoC native truth mirror, or inspect ZIP with bounded byte ranges."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import re
import urllib.request
import zipfile

URL='https://huggingface.co/datasets/GlowBond/EuRoC_MAV_Dataset/resolve/main/machine_hall.zip'
SIZE=12683729426
OPENVINS_COMMIT='69488123ed9362dd44b6f28e7f4680abbff1442b'
SEQUENCES=('MH_01_easy','MH_02_easy','MH_03_medium','MH_04_difficult','MH_05_difficult')
class RangeReader(io.RawIOBase):
    def __init__(self,url,size):self.url=url;self.size=size;self.position=0;self.received=0;self.requests=[];self.cache={}
    def seekable(self):return True
    def readable(self):return True
    def tell(self):return self.position
    def seek(self,offset,whence=0):
        self.position=offset if whence==0 else self.position+offset if whence==1 else self.size+offset
        if not 0<=self.position<=self.size:raise ValueError('range seek outside archive')
        return self.position
    def read(self,size=-1):
        if size<0:size=self.size-self.position
        end=min(self.size,self.position+size);start=self.position
        if end==start:return b''
        for (a,b),data in self.cache.items():
            if a<=start and end<=b:self.position=end;return data[start-a:end-a]
        if end-start>32*1024*1024:raise ValueError('refuse large range request')
        request=urllib.request.Request(self.url+'?download=true&range_start='+str(start),headers={'Range':f'bytes={start}-{end-1}','User-Agent':'EuRoC-native-truth-audit/1.0'})
        with urllib.request.urlopen(request,timeout=90) as response:
            expected=f'bytes {start}-{end-1}/{self.size}'
            if response.status!=206 or response.headers.get('Content-Range')!=expected:
                raise ValueError('server did not honor requested byte range; refuse full download')
            data=response.read(end-start+1)
        if len(data)!=end-start:raise ValueError('incomplete range response')
        self.cache[(start,end)]=data;self.position=end;self.received+=len(data);self.requests.append(dict(start=start,end=end,bytes=len(data)))
        return data

def fetch(output):
    output=Path(output)
    if output.exists() and any(output.iterdir()):raise ValueError('native truth output must be new')
    output.mkdir(parents=True,exist_ok=True);reader=RangeReader(URL,SIZE)
    with zipfile.ZipFile(reader) as archive:
        entries=archive.infolist()
        (output/'archive_members.json').write_text(json.dumps([dict(name=e.filename,size=e.file_size,compressed=e.compress_size,method=e.compress_type) for e in entries],indent=2)+'\n')
        selected=[e for e in entries if re.search(r'MH_0[1-5]_(?:easy|medium|difficult)/mav0/(?:state_groundtruth_estimate0/(?:data.csv|sensor.yaml)|(?:imu0|cam0)/sensor.yaml)$',e.filename)]
        if not selected:raise ValueError('native members missing; inspect archive listing, no bulk download performed')
        records=[]
        for entry in selected:
            if entry.file_size>32*1024*1024:raise ValueError('unexpectedly large truth member')
            body=archive.read(entry)
            relative=entry.filename[entry.filename.index('MH_'):];destination=output/relative
            destination.parent.mkdir(parents=True,exist_ok=True);destination.write_bytes(body)
            records.append(dict(member=entry.filename,path=relative,size=len(body),sha256=hashlib.sha256(body).hexdigest(),zip_crc32=entry.CRC))
            print('EXTRACTED',relative,len(body),flush=True)
    manifest=dict(source=URL,archive_size=SIZE,transport='HTTPS verified; exact HTTP 206 ranges; ZIP CRC validation',
        mirror_not_independent_ground_truth_certification=True,received_bytes=reader.received,requests=reader.requests,files=records)
    (output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    return manifest

def fetch_openvins(output):
    output=Path(output)
    if output.exists() and any(output.iterdir()):raise ValueError('native truth output must be new')
    output.mkdir(parents=True,exist_ok=True);records=[]
    for sequence in SEQUENCES:
        url=f'https://raw.githubusercontent.com/rpng/open_vins/{OPENVINS_COMMIT}/ov_data/euroc_mav/{sequence}.csv'
        with urllib.request.urlopen(url,timeout=90) as response:body=response.read(10*1024*1024+1)
        if len(body)>10*1024*1024 or not body.startswith(b'#timestamp, p_RS_R_x'):raise ValueError('unexpected native CSV')
        destination=output/(sequence+'.csv');destination.write_bytes(body)
        records.append(dict(sequence=sequence,url=url,path=destination.name,size=len(body),sha256=hashlib.sha256(body).hexdigest()))
        print('EXTRACTED',sequence,len(body),flush=True)
    manifest=dict(commit=OPENVINS_COMMIT,source='OpenVINS ov_data mirror of EuRoC native CSV; verify against local TUM before use',files=records)
    (output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n');return manifest

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--source',choices=('openvins','zip-ranges'),default='openvins');args=parser.parse_args()
    (fetch_openvins if args.source=='openvins' else fetch)(args.output)
