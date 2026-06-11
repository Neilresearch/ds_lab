import numpy as np

#假设数据格式是 n_samples*n_dims 的np.ndarray
class GMM:
    def __init__(self,n_groups,max_n_iters):
        self.n_groups = n_groups
        self.max_n_iters = max_n_iters

    def fit(self,):
        alpha = np.random.randn(self.n_groups)
# 