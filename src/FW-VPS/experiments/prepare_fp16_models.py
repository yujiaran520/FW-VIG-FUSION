#!/usr/bin/env python3
"""Offline derived mixed-FP16 artifacts; production retains its float32 C ABI."""
import argparse
from collections import Counter
import hashlib
import importlib.metadata
import json
from pathlib import Path


ROOT=Path(__file__).resolve().parents[3]
# Fixed before real inference: preserve normalization/scoring and literal values.
SENSITIVE_OPS=('Constant','Softmax','LogSoftmax','Log','Exp','Sigmoid',
               'LayerNormalization','Pow','ReduceSum','ReduceMean','Sqrt','Clip','Div')


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def interface(model):
    return {group:[dict(name=v.name,dtype=v.type.tensor_type.elem_type,
                       shape=[d.dim_param if d.dim_param else d.dim_value for d in v.type.tensor_type.shape.dim])
                   for v in getattr(model.graph,group)] for group in ('input','output')}


def statistics(model):
    import onnx
    import numpy as np
    initializers=Counter();elements=Counter()
    for tensor in model.graph.initializer:
        name=onnx.TensorProto.DataType.Name(tensor.data_type)
        initializers[name]+=1;elements[name]+=int(np.prod(tensor.dims))
    values=Counter(onnx.TensorProto.DataType.Name(v.type.tensor_type.elem_type)
                   for v in [*model.graph.input,*model.graph.output,*model.graph.value_info]
                   if v.type.HasField('tensor_type') and v.type.tensor_type.elem_type)
    return dict(nodes=len(model.graph.node),operators=dict(Counter(n.op_type for n in model.graph.node)),
                initializers=dict(initializers),initializer_elements=dict(elements),value_info_dtypes=dict(values))


def convert(source):
    import onnx
    from onnxconverter_common import float16
    model=onnx.load(source)
    if any(t.data_type==onnx.TensorProto.FLOAT16 for t in model.graph.initializer):
        raise ValueError('Refuse already-half source')
    original_interface=interface(model)
    blocked=sorted(set(float16.DEFAULT_OP_BLOCK_LIST)|set(SENSITIVE_OPS))
    # The converter does not update original Cast(to=FLOAT) attributes. Preserve
    # only those named nodes, NOT the Cast operator type: type-blocking would
    # recursively block the converter's newly inserted Cast nodes as well.
    explicit_casts=[]
    for index,node in enumerate(model.graph.node):
        if node.op_type=='Cast':
            if not node.name:node.name=f'preserve_explicit_cast_{index}'
            explicit_casts.append(node.name)
    converted=float16.convert_float_to_float16(model,keep_io_types=True,op_block_list=blocked,
        node_block_list=explicit_casts,min_positive_val=0.,max_finite_val=65504.,disable_shape_infer=False)
    onnx.checker.check_model(converted)
    if interface(converted)!=original_interface:raise ValueError('External ABI changed')
    stats=statistics(converted)
    if not stats['initializer_elements'].get('FLOAT16',0):raise ValueError('No FP16 weights produced')
    return converted,dict(source_sha256=sha(source),source=str(Path(source).resolve()),
        interface=original_interface,source_graph=statistics(onnx.load(source)),converted_graph=stats,
        keep_io_types=True,op_block_list=blocked,node_block_list=explicit_casts,min_positive_val=0.,max_finite_val=65504.,
        normalization_and_score_fp32=True,pure_fp16=False)


def prepare(output):
    import onnx
    output.mkdir(parents=True,exist_ok=False)
    records={}
    for name,original in (('superpoint','superpoint.onnx'),('lightglue','superpoint_lightglue_fused.onnx')):
        source=ROOT/'ThirdParty/supervins_onnx/models'/original;before=sha(source)
        converted,meta=convert(source);destination=output/(name+'_mixed_fp16.onnx')
        with destination.open('xb') as stream:stream.write(converted.SerializeToString())
        onnx.checker.check_model(str(destination));assert sha(source)==before
        records[name]=dict(meta,path=str(destination.resolve()),sha256=sha(destination),bytes=destination.stat().st_size)
    manifest=dict(format='fw-vps-mixed-fp16-v1',models=records,
        tools={k:importlib.metadata.version(k) for k in ('onnx','onnxconverter-common','protobuf','numpy')},
        converter_sha256=sha(__file__),no_training=True,no_calibration_data=True,
        no_threshold_tuning=True,original_models_preserved=True,production_abi='float32',
        note='Mixed precision, NOT all-FP16 or TensorRT; original CUDA ORT bridge unchanged')
    with (output/'manifest.json').open('x') as stream:json.dump(manifest,stream,indent=2);stream.write('\n')
    print(json.dumps({k:dict(path=v['path'],sha256=v['sha256'],bytes=v['bytes'],
        initializer_elements=v['converted_graph']['initializer_elements']) for k,v in records.items()},indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();prepare(args.output.resolve())
