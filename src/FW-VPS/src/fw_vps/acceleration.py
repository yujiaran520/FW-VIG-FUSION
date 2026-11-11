"""Optional raw-array CUDA backend. No pip OpenCV/CUDA dependency replacement."""
import ctypes
from pathlib import Path

import cv2
import numpy as np


def library():
    from ament_index_python.packages import get_package_prefix
    path=Path(get_package_prefix('fw_vps'))/'lib/libfw_vps_hamming.so'
    lib=ctypes.CDLL(str(path))
    lib.fw_vps_cuda_error.restype=ctypes.c_char_p
    lib.fw_vps_hamming_create.argtypes=[ctypes.c_void_p,ctypes.c_int,ctypes.c_int]
    lib.fw_vps_hamming_create.restype=ctypes.c_void_p
    lib.fw_vps_hamming_knn.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int,ctypes.c_void_p]
    lib.fw_vps_hamming_knn.restype=ctypes.c_int
    lib.fw_vps_hamming_destroy.argtypes=[ctypes.c_void_p]
    return lib


class CudaHamming:
    """Resident reference, synchronous end-to-end top2 including transfers."""
    def __init__(self,descriptors):
        d=np.ascontiguousarray(descriptors)
        if d.dtype!=np.uint8 or d.ndim!=2 or len(d)<2:raise ValueError('CUDA Hamming requires >=2 uint8 rows')
        self.lib=library();self.cols=d.shape[1]
        self.handle=self.lib.fw_vps_hamming_create(d.ctypes.data,len(d),self.cols)
        if not self.handle:raise RuntimeError(self.lib.fw_vps_cuda_error().decode())

    def knnMatch(self,descriptors,k=2):
        d=np.ascontiguousarray(descriptors)
        if k!=2 or d.dtype!=np.uint8 or d.ndim!=2 or d.shape[1]!=self.cols:raise ValueError('Invalid Hamming query')
        output=np.empty((len(d),4),np.int32)
        if self.lib.fw_vps_hamming_knn(self.handle,d.ctypes.data,len(d),output.ctypes.data):
            raise RuntimeError(self.lib.fw_vps_cuda_error().decode())
        return [[cv2.DMatch(i,int(a),float(b)),cv2.DMatch(i,int(c),float(e))] for i,(a,b,c,e) in enumerate(output)]

    def __del__(self):
        if getattr(self,'handle',None):self.lib.fw_vps_hamming_destroy(self.handle);self.handle=None
