import numpy as np
import pytest
import cv2

from fw_vps.matching import Options


def test_acceleration_configuration_is_explicit():
    with pytest.raises(ValueError,match='hamming_backend'):Options(hamming_backend='auto_silent').validate()
    with pytest.raises(ValueError,match='AKAZE'):Options(detector='rootsift',hamming_backend='cuda').validate()
    Options(hamming_backend='cuda').validate()


def test_exact_cuda_hamming_if_built():
    from fw_vps.acceleration import CudaHamming
    from ament_index_python.packages import get_package_prefix
    from pathlib import Path
    if not (Path(get_package_prefix('fw_vps'))/'lib/libfw_vps_hamming.so').exists():pytest.skip('optional CUDA library not built')
    rng=np.random.default_rng(7)
    for width in (1,32,61,64):
        train=rng.integers(0,256,(259,width),np.uint8);train[1]=train[0]
        query=np.vstack([train[:3],rng.integers(0,256,(100,width),np.uint8)])
        baseline=cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(query,train,k=2)
        cuda=CudaHamming(train)
        for _ in range(2):
            result=cuda.knnMatch(query,k=2)
            assert [[(m.trainIdx,m.distance) for m in p] for p in result]==[[(m.trainIdx,m.distance) for m in p] for p in baseline]
        assert cuda.knnMatch(query[:0],k=2)==[]
        with pytest.raises(ValueError):cuda.knnMatch(query.astype(np.float32),k=2)
        with pytest.raises(ValueError):cuda.knnMatch(query,k=1)
