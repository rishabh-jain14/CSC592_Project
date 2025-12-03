import os
import numpy as np

data = np.load("/home/data1/Projects/rjain29/super-res/data/NPY_train/imgs/StLouis_wv_1668.npy", allow_pickle=True)
data1 = np.load("/home/data1/Projects/rjain29/super-res/test/Mexico_test_1_2_SRNODPP.npy", allow_pickle=True)
print(data)
print(data.shape)
print(data1)
print(data1.shape)