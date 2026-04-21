import numpy as np


class BatteryEKF:
    def __init__(self, Q_total, R0, R1, C1, dt):
        # 电池参数
        self.Q = Q_total  # 额定容量 (Ah)
        self.R0 = R0  # 欧姆内阻 (Ω)
        self.R1 = R1  # 极化内阻 (Ω)
        self.C1 = C1  # 极化电容 (F)
        self.dt = dt  # 采样间隔 (秒)

        # EKF初始化
        self.x = np.array([[1.0], [0.0]])  # 状态向量 [SOC, V_RC]^T
        self.P = np.eye(2) * 0.01  # 误差协方差矩阵
        self.Q_noise = np.diag([1e-5, 1e-4])  # 过程噪声协方差
        self.R_noise = np.array([[1e-3]])  # 观测噪声协方差

    def predict(self, I):
        """
        预测步骤：根据电流I预测下一时刻的状态

        参数:
            I: 当前电流 (A)，充电为正，放电为负
        """
        # 计算极化电压的衰减系数
        a = np.exp(-self.dt / (self.R1 * self.C1))

        # 状态转移矩阵 F (2x2)
        # SOC的变化不直接依赖于V_RC，所以F[0,1]=0
        # V_RC按指数衰减，衰减系数为a
        F = np.array([[1, 0],
                      [0, a]])

        # 输入矩阵 B (2x1)
        # SOC变化率 = -I / (3600 * Q)  (电流除以总电荷量，转换为小时)
        # V_RC变化 = R1 * I * (1-a)   (极化电压对电流的响应)
        B = np.array([[-self.dt / (3600 * self.Q)],
                      [self.R1 * (1 - a)]])

        # 状态预测: x_k = F * x_{k-1} + B * I
        self.x = F @ self.x + B * I

        # 协方差预测: P_k = F * P_{k-1} * F^T + Q
        self.P = F @ self.P @ F.T + self.Q_noise

    def update(self, V_measured, I, V_oc_func):
        """
        更新步骤：根据测量的端电压修正SOC估计

        参数:
            V_measured: 测量的端电压 (V)
            I: 当前电流 (A)，充电为正，放电为负
            V_oc_func: OCV-SOC查表函数，输入SOC返回开路电压

        返回:
            更新后的SOC估计值
        """
        soc = self.x[0, 0]  # 当前SOC估计
        V_rc = self.x[1, 0]  # 当前极化电压估计

        # 观测方程: V_t = V_oc(SOC) + R0*I - V_RC
        # NASA数据：放电时I<0，R0*I为负数，端电压下降（符合物理规律）
        V_oc = V_oc_func(soc)
        V_pred = V_oc + self.R0 * I - V_rc

        # 数值微分计算雅可比矩阵 H
        # H = [dV_oc/dSOC, dV_t/dV_RC] = [dV_oc/dSOC, -1]
        delta_soc = 0.001
        dVoc_dSOC = (V_oc_func(soc + delta_soc) - V_oc_func(soc - delta_soc)) / (2 * delta_soc)
        H = np.array([[dVoc_dSOC, -1]])

        # 计算卡尔曼增益 K
        S = H @ self.P @ H.T + self.R_noise  # 新息协方差
        K = self.P @ H.T @ np.linalg.inv(S)  # 卡尔曼增益 (2x1)

        # 状态更新: x_k = x_k + K * (V_measured - V_pred)
        innovation = V_measured - V_pred  # 新息（测量残差）
        self.x = self.x + K * innovation

        # 协方差更新: P_k = (I - K*H) * P_k
        self.P = (np.eye(2) - K @ H) @ self.P

        return self.x[0, 0]  # 返回更新后的SOC
