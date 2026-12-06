"""D 的 Task 3 策略特征：HOG + 像素 PCA 融合。

本模块归 D 维护。融合特征用 sklearn 兼容的 transformer 实现，像素分支的
StandardScaler、PCA 与平衡系数只在 fit() 的训练数据上学习，避免数据泄露。
公共 model.py 的 build_pipeline 通过 feature == "hog_pixels" 分支接入本类，
参数 pixel_balance 对应 balance，refit/test 因此可以直接重建策略模型。

输入约定与 model.py 一致：fashion 数据集先经 normalize（/255）再进本 transformer，
接收 shape 为 (N, 28, 28) 的 float32 灰度图。
"""
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from model import hog_features


def _pixels(X):
    return X.reshape(len(X), -1).astype(np.float32)


class HogPixelFusion(BaseEstimator, TransformerMixin):
    """HOG 特征与像素 PCA 特征拼接。

    balance=True 时，把像素分支整体乘以一个系数，使其在训练集上的平均平方范数
    与 HOG 分支相同；否则像素分支（标准化后的 PCA 分量）在线性核点积中约占
    96% 的权重。系数只由训练数据确定。
    """

    def __init__(self, orientations=9, pixels_per_cell=(4, 4), cells_per_block=(2, 2),
                 block_norm="L2-Hys", pca_variance=0.95, balance=False):
        # sklearn 约定：构造函数原样保存参数，类型转换放到使用处。
        self.orientations = orientations
        self.pixels_per_cell = pixels_per_cell
        self.cells_per_block = cells_per_block
        self.block_norm = block_norm
        self.pca_variance = pca_variance
        self.balance = balance

    def _hog(self, X):
        return hog_features(X, self.orientations, tuple(self.pixels_per_cell),
                            tuple(self.cells_per_block), self.block_norm)

    def _pixel_part(self, X):
        return self.pca_.transform(self.scaler_.transform(_pixels(X)))

    def _fit(self, X):
        z = _pixels(X)
        self.scaler_ = StandardScaler().fit(z)
        self.pca_ = PCA(n_components=self.pca_variance, svd_solver="full").fit(
            self.scaler_.transform(z))
        hog_part, pix_part = self._hog(X), self._pixel_part(X)
        self.pixel_scale_ = 1.0
        if self.balance:
            self.pixel_scale_ = float(np.sqrt((hog_part ** 2).sum(1).mean()
                                              / (pix_part ** 2).sum(1).mean()))
        return hog_part, pix_part

    def fit(self, X, y=None):
        self._fit(X)
        return self

    def transform(self, X):
        return np.hstack([self._hog(X), self.pixel_scale_ * self._pixel_part(X)])

    def fit_transform(self, X, y=None):
        # 训练时 HOG 只算一次。
        hog_part, pix_part = self._fit(X)
        return np.hstack([hog_part, self.pixel_scale_ * pix_part])
