"""Release tests use explicit synthetic metadata, never a private flight dataset."""
from pathlib import Path

import pytest
import yaml


@pytest.fixture(autouse=True)
def synthetic_default_bag_metadata(tmp_path,monkeypatch):
    from fw_vig_fusion import configuration
    root=Path(__file__).resolve().parent
    original=configuration.resolve_path
    missing=(root/'data/ROS2/FGI_Masala/60_2').resolve()
    synthetic=tmp_path/'synthetic_default_bag';synthetic.mkdir()
    (synthetic/'metadata.yaml').write_text(yaml.safe_dump({'rosbag2_bagfile_information':{
        'starting_time':{'nanoseconds_since_epoch':10**18},'duration':{'nanoseconds':400*10**9}}}))
    def resolve(value,base):
        result=original(value,base)
        return synthetic if result==missing else result
    monkeypatch.setattr(configuration,'resolve_path',resolve)
