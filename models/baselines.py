import torch
import torch.nn as nn
import numpy as np
from sklearn.svm import SVR


class GRUModel(nn.Module):
    """
    GRU基线模型
    结构：GRU层 + 全连接层
    """

    def __init__(self, input_size, hidden_size=128, num_layers=2, dropout=0.2):
        super(GRUModel, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )

        self.fc = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Linear(hidden_size // 2, 1)
        )

    def forward(self, x):
        gru_out, _ = self.gru(x)
        last_step = gru_out[:, -1, :]
        output = self.fc(last_step)
        return output


class BiLSTMModel(nn.Module):
    """
    双向LSTM基线模型
    结构：Bi-LSTM层 + 全连接层
    """

    def __init__(self, input_size, hidden_size=128, num_layers=2, dropout=0.2):
        super(BiLSTMModel, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        self.bilstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=True
        )

        self.fc = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size),  # *2因为双向
            nn.ReLU(),
            nn.Linear(hidden_size, 1)
        )

    def forward(self, x):
        bilstm_out, _ = self.bilstm(x)
        last_step = bilstm_out[:, -1, :]
        output = self.fc(last_step)
        return output


class TraditionalLSTMModel(nn.Module):
    """
    传统LSTM基线模型（无注意力机制）
    结构：LSTM层 + 全连接层
    """

    def __init__(self, input_size, hidden_size=128, num_layers=2, dropout=0.2):
        super(TraditionalLSTMModel, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )

        self.fc = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Linear(hidden_size // 2, 1)
        )

    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        last_step = lstm_out[:, -1, :]
        output = self.fc(last_step)
        return output


class SVRWrapper:
    """
    SVR包装类（用于统一接口）
    注意：SVR需要展平时间序列输入
    """

    def __init__(self, input_size, window_size, C=1.0, kernel='rbf'):
        self.window_size = window_size
        self.flat_size = input_size * window_size
        self.svr = SVR(C=C, kernel=kernel, epsilon=0.01)

    def flatten_input(self, X_tensor):
        """将[batch, window, features]展平为[batch, window*features]"""
        if isinstance(X_tensor, torch.Tensor):
            X_np = X_tensor.numpy()
        else:
            X_np = X_tensor
        return X_np.reshape(X_np.shape[0], -1)

    def _check_and_clean_nan(self, X_flat):
        """检查并清理NaN值"""
        nan_mask = np.isnan(X_flat)
        if nan_mask.any():
            print(f"⚠️  检测到 {nan_mask.sum()} 个NaN值，正在进行清理...")
            for col in range(X_flat.shape[1]):
                col_data = X_flat[:, col]
                nan_indices = np.isnan(col_data)
                if nan_indices.any():
                    mean_val = np.nanmean(col_data)
                    X_flat[nan_indices, col] = mean_val
        return X_flat

    def fit(self, X, y):
        X_flat = self.flatten_input(X)
        X_flat = self._check_and_clean_nan(X_flat)
        y_np = y.numpy().flatten() if isinstance(y, torch.Tensor) else y.flatten()

        if np.isnan(y_np).any():
            print("⚠️  y中包含NaN值，正在清理...")
            valid_mask = ~np.isnan(y_np)
            X_flat = X_flat[valid_mask]
            y_np = y_np[valid_mask]

        self.svr.fit(X_flat, y_np)

    def predict(self, X):
        X_flat = self.flatten_input(X)
        X_flat = self._check_and_clean_nan(X_flat)
        pred = self.svr.predict(X_flat)
        return torch.FloatTensor(pred).view(-1, 1)

    def to(self, device):
        """SVR不需要GPU，返回self"""
        return self

    def eval(self):
        return self

    def train(self):
        return self

