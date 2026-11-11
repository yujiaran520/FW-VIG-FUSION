import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest
import rclpy
from rclpy.context import Context
from rclpy.parameter import Parameter
from rclpy.serialization import serialize_message
from nav_msgs.msg import Odometry
from std_msgs.msg import Bool


path=Path(__file__).resolve().parents[1]/'scripts/vio_throttle.py'
spec=importlib.util.spec_from_file_location('tested_vio_throttle',path)
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)


def messages():
    result=[]
    for i in range(160):
        m=Odometry();ns=1626088394419980300+i*62500000+(i%3-1)*100000
        m.header.stamp.sec,m.header.stamp.nanosec=divmod(ns,10**9)
        m.header.frame_id=m.child_frame_id='map'
        m.pose.pose.position.x=i*.123;m.pose.pose.position.y=-i*.456;m.pose.pose.position.z=60.
        m.pose.pose.orientation.w=1.
        m.twist.twist.linear.x=i*.5;m.twist.twist.angular.z=-i*.01
        m.pose.covariance=[j*.01 for j in range(36)];m.twist.covariance=[j*.02 for j in range(36)]
        result.append(m)
    return result


@pytest.mark.parametrize('rate,expected',[(0.,160),(16.,160),(32.,160),(10.,100),(5.,50)])
def test_whole_messages_are_selected_by_identity_and_never_modified(rate,expected):
    context=Context();rclpy.init(args=[],context=context)
    node=module.VioThrottle(context=context,use_global_arguments=False,parameter_overrides=[
        Parameter('frequency_hz',value=rate),Parameter('source_frequency_hz',value=16.)])
    outputs=[];node.pub=SimpleNamespace(publish=outputs.append)
    source=messages();before=[bytes(serialize_message(m)) for m in source]
    try:
        for msg in source:node.on_odom(msg)
        assert len(outputs)==expected and node.received==len(source) and node.forwarded==expected
        assert [bytes(serialize_message(m)) for m in source]==before
        ids={id(m):i for i,m in enumerate(source)}
        indices=[ids[id(m)] for m in outputs]
        assert indices==sorted(indices)
        assert [bytes(serialize_message(m)) for m in outputs]==[before[i] for i in indices]
        if rate==16.:assert outputs==source
        assert not node.set_parameters([Parameter('frequency_hz',value=7.)])[0].successful
    finally:node.destroy_node();rclpy.shutdown(context=context)


def test_reset_and_frame_changes_only_reset_selection_not_messages():
    context=Context();rclpy.init(args=[],context=context)
    node=module.VioThrottle(context=context,use_global_arguments=False,parameter_overrides=[Parameter('source_frequency_hz',value=16.),Parameter('frequency_hz',value=10.)])
    outputs=[];node.pub=SimpleNamespace(publish=outputs.append);source=messages()
    try:
        node.on_odom(source[0]);node.on_odom(source[1]);assert outputs==[source[0]]
        node.on_reset(Bool(data=True));node.on_odom(source[1]);assert outputs[-1] is source[1]
        source[2].header.frame_id='new_map';node.on_odom(source[2]);assert outputs[-1] is source[2]
    finally:node.destroy_node();rclpy.shutdown(context=context)


def test_default_node_forwards_all_original_messages():
    context=Context();rclpy.init(args=[],context=context)
    node=module.VioThrottle(context=context,use_global_arguments=False)
    outputs=[];node.pub=SimpleNamespace(publish=outputs.append);source=messages()
    try:
        assert node.get_parameter('frequency_hz').value==0. and node.gate.passthrough
        for msg in source:node.on_odom(msg)
        assert outputs==source and all(a is b for a,b in zip(outputs,source))
    finally:node.destroy_node();rclpy.shutdown(context=context)
