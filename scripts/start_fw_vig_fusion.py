#!/usr/bin/env python3
"""Start configured localization nodes. Does not play bags or download maps."""
import argparse
from pathlib import Path
import subprocess

from fw_vig_fusion.runtime import ROOT,stop


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=ROOT/'src/fw_vig_fusion/config/fgi_vig_fusion.yaml')
    parser.add_argument('--backend',choices=['classical','onnx'])
    args=parser.parse_args()
    command=['ros2','launch','fw_vig_fusion','fw_vig_fusion.launch.py',f'config:={args.config.resolve()}']
    if args.backend:command.append(f'backend:={args.backend}')
    process=subprocess.Popen(command,start_new_session=True)
    try:return process.wait()
    except KeyboardInterrupt:return 0
    finally:stop(process)


if __name__=='__main__':raise SystemExit(main())
