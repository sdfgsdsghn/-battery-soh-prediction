import numpy as np


class KalmanFilter:
    """
    卡尔曼滤波器：用于平滑电池 SOH 预测结果
    """

    def __init__(self, process_noise=1e-5, measurement_noise=1e-2, initial_variance=1.0):
        """
        初始化卡尔曼滤波器

        参数:
            process_noise: 过程噪声 (Q)，系统模型的不确定性
            measurement_noise: 测量噪声 (R)，观测值的不确定性
            initial_variance: 初始估计方差 (P)
        """
        self.Q = process_noise
        self.R = measurement_noise
        self.P = initial_variance
        self.x = None  # 状态估计值

    def update(self, measurement):
        """
        更新卡尔曼滤波器状态

        参数:
            measurement: 当前测量值（模型预测值）

        返回:
            平滑后的估计值
        """
        if self.x is None:
            # 第一次调用，用测量值初始化
            self.x = measurement
            return self.x

        # 1. 预测步骤
        x_pred = self.x  # 状态预测（电池容量缓慢变化，假设不变）
        P_pred = self.P + self.Q  # 协方差预测

        # 2. 更新步骤
        K = P_pred / (P_pred + self.R)  # 卡尔曼增益
        self.x = x_pred + K * (measurement - x_pred)  # 状态更新
        self.P = (1 - K) * P_pred  # 协方差更新

        return self.x

    def smooth_sequence(self, measurements):
        """
        对整个序列进行平滑

        参数:
            measurements: 原始预测序列

        返回:
            平滑后的序列
        """
        self.x = None  # 重置状态
        smoothed = []
        for m in measurements:
            smoothed.append(self.update(m))
        return np.array(smoothed)


def apply_kalman_filter(pred_values, process_noise=1e-5, measurement_noise=1e-2):
    """
    便捷函数：直接对预测序列应用卡尔曼滤波

    参数:
        pred_values: 原始预测值数组
        process_noise: 过程噪声（越小越平滑）
        measurement_noise: 测量噪声（越大越信任模型预测）

    返回:
        平滑后的预测值
    """
    kf = KalmanFilter(process_noise=process_noise, measurement_noise=measurement_noise)
    return kf.smooth_sequence(pred_values)
