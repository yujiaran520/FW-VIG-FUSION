#!/usr/bin/env python3
"""Prepare/reference-check a map without starting VINS, VPS matching or UKF."""
import argparse
import json
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from fw_map.map_provider import plan_mapbox, resolve_reference
from fw_vig_fusion.configuration import load_config


def main():
    default = Path(get_package_share_directory('fw_vig_fusion')) / 'config/fgi_vig_fusion.yaml'
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=default)
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument('--plan', action='store_true', help='Print bounded plan only; no HTTP (default)')
    actions.add_argument('--download', action='store_true', help='Prepare authorized Mapbox cache or validate offline map')
    args = parser.parse_args()
    try:
        cfg = load_config(args.config)
        vps = cfg['vps']
        options = vps.get('map', {})
        source = options.get('source', 'offline')
        if not args.download:
            payload = {'source': source, 'reference_image': vps['reference_image'],
                       'exists': Path(vps['reference_image']).is_file(), 'network_requests_made': 0}
            if source == 'mapbox':
                payload['plan'] = plan_mapbox(options.get('mapbox', {}))
                payload['approval_required_for_new_download'] = True
            print(json.dumps(payload, indent=2))
            return
        path = resolve_reference(vps['reference_image'], source, options.get('mapbox', {}))
        print(json.dumps({'reference_image': path, 'source': source,
                          'localization_started': False}, indent=2))
    except (ValueError, RuntimeError, OSError, ImportError) as error:
        parser.exit(2, f'Map preparation failed: {error}\n')


if __name__ == '__main__':
    main()
