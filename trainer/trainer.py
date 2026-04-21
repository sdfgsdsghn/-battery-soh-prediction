import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import os
from sklearn.preprocessing import MinMaxScaler
from utils.processing import clean_with_3sigma, get_wavelet_trend


class BatteryTrainer:
    def __init__(self, model=None, lr=0.001, use_physics=True):
        self.model = model
        self.use_physics = use_physics
        if model is not None:
            self.optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        self.criterion = nn.MSELoss()
        self.scaler = MinMaxScaler()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def prepare_data(self, data_source, window_size=10):
        """
        【专业版】数据加载：支持多文件合并、3σ清洗、小波分解、全局归一化
        """
        # 1. 统一转为列表
        file_list = [data_source] if isinstance(data_source, str) else data_source

        all_features = []

        # 2. 逐个读取文件
        for f in file_list:
            df = pd.read_csv(f)
            if 'battery_id' in df.columns:
                df = df.sort_values(['battery_id', 'cycle'])

            features = df.drop(['cycle', 'battery_id'], axis=1, errors='ignore')
            all_features.append(features)
            print(f"✅ 读取文件: {os.path.basename(f)}")

        # 3. 合并所有电池数据为一个大表
        combined_df = pd.concat(all_features, axis=0)
        data_values = combined_df.values

        # 4. 【新增】3σ 过滤异常值
        cap_col = data_values[:, 0]
        data_values[:, 0] = clean_with_3sigma(cap_col)
        print("🧹 完成 3σ 异常值过滤")

        # 5. 【新增】小波分解提取趋势
        data_values[:, 0] = get_wavelet_trend(data_values[:, 0])
        print("🌊 完成小波分解（提取趋势）")

        # 6. 【核心修复】全局统一归一化（只 fit 一次，解决图表断崖问题）
        scaled_data = self.scaler.fit_transform(data_values)
        print("📏 完成全局归一化（只定一把尺子）")

        # 7. 创建时间序列窗口
        X, y, last_caps = [], [], []
        for i in range(len(scaled_data) - window_size):
            X.append(scaled_data[i:i + window_size, :])
            y.append(scaled_data[i + window_size, 0])
            last_caps.append(scaled_data[i + window_size - 1, 0])

        print(f"📦 数据构建完成：总样本数 {len(X)}")

        return (torch.FloatTensor(np.array(X)),
                torch.FloatTensor(np.array(y)).view(-1, 1),
                torch.FloatTensor(np.array(last_caps)).view(-1, 1))

    def train(self, train_loader, epochs=100):
        self.model.to(self.device)
        print(f"训练设备: {self.device}")
        print(f"物理约束: {'启用' if self.use_physics else '关闭'}")

        for epoch in range(epochs):
            self.model.train()
            total_loss = 0
            for batch_x, batch_y, batch_last_cap in train_loader:
                batch_x, batch_y = batch_x.to(self.device), batch_y.to(self.device)
                batch_last_cap = batch_last_cap.to(self.device)

                self.optimizer.zero_grad()

                outputs = self.model(batch_x)
                if len(outputs) == 2:
                    pred, trend = outputs
                else:
                    pred = outputs[0]
                    trend = outputs[1] if len(outputs) > 1 else None

                data_loss = self.criterion(pred, batch_y)

                if self.use_physics and trend is not None:
                    physics_loss = self.model.get_physics_loss(trend, batch_last_cap)
                    loss = data_loss + physics_loss
                else:
                    loss = data_loss

                loss.backward()
                self.optimizer.step()
                total_loss += loss.item()

            if (epoch + 1) % 50 == 0:
                print(f"Epoch [{epoch + 1}/{epochs}], Loss: {total_loss / len(train_loader):.6f}")
