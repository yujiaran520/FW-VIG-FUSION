"""Optional offline converter tests; no real weights, CUDA, or system ORT needed."""
import hashlib
import importlib
from pathlib import Path

import numpy as np
import pytest


def module(monkeypatch):
    pytest.importorskip('onnx');pytest.importorskip('onnxconverter_common')
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'experiments'))
    return importlib.import_module('prepare_fp16_models')


def tiny(path,half=False,blocked_terminal=False):
    import onnx
    from onnx import helper as h,TensorProto as t,numpy_helper
    weights=np.eye(4,dtype=np.float16 if half else np.float32)
    nodes=[h.make_node('MatMul',['x','w'],['m'],name='linear'),
           h.make_node('Cast',['m'],['cast'],name='original_cast',to=t.FLOAT),
           h.make_node('Softmax',['cast'],['y' if blocked_terminal else 'prob'],name='stable_score',axis=-1)]
    if not blocked_terminal:nodes.append(h.make_node('Identity',['prob'],['y'],name='public_output'))
    graph=h.make_graph(nodes,'synthetic',[h.make_tensor_value_info('x',t.FLOAT,[1,4])],
        [h.make_tensor_value_info('y',t.FLOAT,[1,4])],[numpy_helper.from_array(weights,'w')])
    onnx.save(h.make_model(graph,opset_imports=[h.make_opsetid('',17)]),path)


def test_keep_io_and_explicit_cast_and_score_fp32_without_recursive_cast_block(tmp_path,monkeypatch):
    conversion=module(monkeypatch);import onnx
    path=tmp_path/'tiny.onnx';tiny(path);before=hashlib.sha256(path.read_bytes()).hexdigest()
    model,meta=conversion.convert(path)
    onnx.checker.check_model(model,full_check=True)
    assert conversion.interface(model)==conversion.interface(onnx.load(path))
    assert meta['converted_graph']['initializer_elements']['FLOAT16']==16
    assert 'Cast' not in meta['op_block_list'] and 'original_cast' in meta['node_block_list']
    assert 'Softmax' in meta['op_block_list'] and not meta['pure_fp16']
    cast=next(n for n in model.graph.node if n.name=='original_cast')
    assert next(a.i for a in cast.attribute if a.name=='to')==onnx.TensorProto.FLOAT
    assert len(model.graph.node)<30 and hashlib.sha256(path.read_bytes()).hexdigest()==before


def test_reject_already_half_source(tmp_path,monkeypatch):
    conversion=module(monkeypatch);p=tmp_path/'half.onnx';tiny(p,half=True)
    with pytest.raises(ValueError,match='already-half'):conversion.convert(p)


def test_reject_converter_bug_that_changes_blocked_terminal_public_dtype(tmp_path,monkeypatch):
    conversion=module(monkeypatch);p=tmp_path/'terminal.onnx';tiny(p,blocked_terminal=True)
    with pytest.raises(ValueError,match='External ABI'):conversion.convert(p)


def test_refuse_overwrite_of_existing_model_directory(tmp_path,monkeypatch):
    conversion=module(monkeypatch);path=tmp_path/'models';path.mkdir();original=path/'user.onnx';original.write_bytes(b'preserve')
    with pytest.raises(FileExistsError):conversion.prepare(path)
    assert original.read_bytes()==b'preserve'
