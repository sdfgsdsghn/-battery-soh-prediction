import torch
import torch.nn as nn


class OptimizedBatteryNet(nn.Module):
    """
    恢复版本：稳定的双分支物理约束模型
    结构：趋势分支（线性） + 波动分支（LSTM+Attention）
    """

    def __init__(self, config):
        super().__init__()

        input_size = config['input_size']
        hidden_size = config['hidden_size']
        num_layers = config.get('num_layers', 2)

        # --- 物理约束参数 ---
        self.alpha = config.get('alpha', 0.0)
        self.epsilon = config.get('epsilon', 0.05)

        # --- 趋势分支：捕捉全局下降趋势 ---
        self.trend_layer = nn.Sequential(
            nn.Linear(input_size, hidden_size // 2),
            nn.ReLU(),
            nn.Linear(hidden_size // 2, 1)
        )

        # --- 波动分支：LSTM + Attention ---
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.2
        )

        self.attention = nn.MultiheadAttention(
            embed_dim=hidden_size,
            num_heads=4,
            batch_first=True
        )

        self.fluct_layer = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Linear(hidden_size // 2, 1)
        )

    def forward(self, x):
        # 1. 趋势预测
        x_mean = torch.mean(x, dim=1)
        trend_pred = self.trend_layer(x_mean)

        # 2. 波动预测 (LSTM 根基)
        lstm_out, _ = self.lstm(x)
        # 使用最后一个时间步作为 Query
        attn_out, _ = self.attention(lstm_out[:, -1:, :], lstm_out, lstm_out)
        fluct_pred = self.fluct_layer(attn_out.squeeze(1))

        # 3. 融合：趋势 + 波动
        final_pred = trend_pred + fluct_pred
        return final_pred, trend_pred

    def get_physics_loss(self, trend_pred, last_known_cap):
        """
        物理约束损失：基于你之前的逻辑（趋势不能超过上一周期容量 + 容忍度）
        """
        diff = trend_pred - last_known_cap
        loss = torch.relu(diff - self.epsilon).mean()
        return self.alpha * loss
