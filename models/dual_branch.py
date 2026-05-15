import torch
import torch.nn as nn


class OptimizedBatteryNet(nn.Module):
    """
    稳定的双分支物理约束模型
    结构：趋势分支（LSTM） + 波动分支（LSTM+Attention）
    """

    def __init__(self, config):
        super().__init__()

        input_size = config['input_size']
        hidden_size = config['hidden_size']
        num_layers = config.get('num_layers', 2)

        self.alpha = config.get('alpha', 0.0)
        self.epsilon = config.get('epsilon', 0.05)

        self.trend_lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size // 2,
            num_layers=1,
            batch_first=True
        )
        self.trend_fc = nn.Linear(hidden_size // 2, 1)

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
        trend_out, _ = self.trend_lstm(x)
        trend_pred = self.trend_fc(trend_out[:, -1, :])

        lstm_out, _ = self.lstm(x)
        attn_out, _ = self.attention(lstm_out, lstm_out, lstm_out)
        attn_out = attn_out[:, -1:, :]  #
        fluct_pred = self.fluct_layer(attn_out.squeeze(1))

        final_pred = trend_pred + fluct_pred
        return final_pred, trend_pred

    def get_physics_loss(self, trend_pred, last_known_cap):
        diff = trend_pred - last_known_cap
        recovery_threshold = self.epsilon

        # 【修复】使用平滑的ReLU避免梯度爆炸
        loss = torch.relu(diff - recovery_threshold)

        # 【修复】添加损失上限,防止单个batch主导训练
        loss = torch.clamp(loss, max=1.0)

        # 【修复】动态调整alpha权重,随训练进程衰减
        physics_weight = self.alpha / (1.0 + torch.abs(diff).mean())

        return physics_weight * loss.mean()
