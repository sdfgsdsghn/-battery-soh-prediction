import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import os
from sklearn.preprocessing import MinMaxScaler
from utils.processing import clean_with_3sigma, get_wavelet_trend


class BatteryTrainer:
    def __init__(self, model=None, lr=0.001, use_physics=True, use_scheduler=True):
        self.model = model
        self.use_physics = use_physics
        self.use_scheduler = use_scheduler
        if model is not None:
            self.optimizer = torch.optim.Adam(model.parameters(), lr=lr)
            if use_scheduler:
                self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                    self.optimizer,
                    T_max=100,
                    eta_min=1e-4
                )
            else:
                self.scheduler = None
        self.criterion = nn.MSELoss()
        self.scaler = MinMaxScaler()          # 归一化特征用
        self.cap_scaler = MinMaxScaler()      # 单独归一化capacity用
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def prepare_data(self, data_source, window_size=10, split_ratio=(0.6, 0.2, 0.2), battery_ids=None):

        file_list = [data_source] if isinstance(data_source, str) else data_source
        all_features = []
        all_capacities = []

        for f in file_list:
            df = pd.read_csv(f)

            if battery_ids and len(battery_ids) > 0:
                if 'battery_id' in df.columns:
                    original_count = len(df)
                    df = df[df['battery_id'].isin(battery_ids)]
                    filtered_count = len(df)
                    print(f"✅ 读取文件: {os.path.basename(f)} | 过滤后: {filtered_count}/{original_count} 条记录")
                    if filtered_count == 0:
                        raise ValueError(f"未找到指定的电池: {battery_ids}")
                else:
                    print("⚠️ 警告: 数据中没有battery_id列，使用全部数据")
            else:
                if 'battery_id' in df.columns:
                    print(f"✅ 读取文件: {os.path.basename(f)} | 包含 {df['battery_id'].nunique()} 颗电池")
                else:
                    print(f"✅ 读取文件: {os.path.basename(f)}")

            if 'battery_id' in df.columns:
                df = df.sort_values(['battery_id', 'cycle'])

            # ===== 关键：capacity单独提取，不参与特征归一化 =====
            if 'capacity' not in df.columns:
                raise ValueError("❌ 数据中没有capacity列！请先运行extract_16_features.py重新生成数据")

            capacity_values = df['capacity'].values.copy()

            # 特征列：去掉cycle、battery_id、capacity、SOH
            features = df.drop(['cycle', 'battery_id', 'capacity', 'SOH'], axis=1, errors='ignore')

            all_features.append(features)
            all_capacities.append(capacity_values)

        # 合并特征和capacity
        combined_features = pd.concat(all_features, axis=0).values
        combined_capacity = np.concatenate(all_capacities, axis=0)

        print(f"   特征维度: {combined_features.shape[1]} | 总行数: {len(combined_features)}")
        print(f"   capacity范围: {combined_capacity.min():.4f} ~ {combined_capacity.max():.4f} Ah")

        # 删除最后3次循环（避免异常数据污染小波分解）
        original_len = len(combined_features)
        if original_len > 3:
            combined_features = combined_features[:-3]
            combined_capacity = combined_capacity[:-3]
            print(f"   ⚠️  删除最后3次循环({original_len}→{len(combined_features)})")

        # 对capacity做3σ清洗+小波分解
        cleaned_cap = clean_with_3sigma(combined_capacity)
        trend_cap = get_wavelet_trend(cleaned_cap)
        print(f"🧹 完成capacity的3σ过滤 + 小波分解")
        print(f"   处理后capacity范围: {trend_cap.min():.4f} ~ {trend_cap.max():.4f} Ah")

        # ===== 时序安全划分 =====
        train_ratio, val_ratio, test_ratio = split_ratio
        n = len(combined_features)
        train_size = int(n * train_ratio)
        val_size = int(n * val_ratio)

        # 特征归一化（只用训练集fit）
        scaled_train = self.scaler.fit_transform(combined_features[:train_size])
        scaled_val = self.scaler.transform(combined_features[train_size:train_size + val_size])
        scaled_test = self.scaler.transform(combined_features[train_size + val_size:])
        scaled_features = np.vstack([scaled_train, scaled_val, scaled_test])

        # capacity归一化（只用训练集fit）
        cap_train = trend_cap[:train_size].reshape(-1, 1)
        self.cap_scaler.fit(cap_train)
        scaled_capacity = self.cap_scaler.transform(trend_cap.reshape(-1, 1)).flatten()

        print(f"📏 完成时序安全归一化 | 划分比例: {train_ratio}:{val_ratio}:{test_ratio}")

        # ===== 构建滑动窗口样本 =====
        X, y, last_caps = [], [], []

        for i in range(len(scaled_features) - window_size):
            X.append(scaled_features[i:i + window_size, :])      # 特征窗口
            y.append(scaled_capacity[i + window_size])             # 目标：下一时刻capacity
            last_caps.append(scaled_capacity[i + window_size - 1]) # 上一时刻capacity（物理约束用）

        print(f"📦 数据构建完成：总样本数 {len(X)}")
        
        # 在 prepare_data 函数末尾（返回前）添加容量范围打印：
        # 打印训练集和测试集的容量范围（使用trend_cap）
        train_cap_range = trend_cap[:train_size]
        test_cap_range = trend_cap[train_size + val_size:]
        print(
            f"📊 训练集容量范围: [{train_cap_range.min():.4f}, {train_cap_range.max():.4f}] Ah")
        print(
            f"📊 测试集容量范围: [{test_cap_range.min():.4f}, {test_cap_range.max():.4f}] Ah")

        return (torch.FloatTensor(np.array(X)),
                torch.FloatTensor(np.array(y)).view(-1, 1),
                torch.FloatTensor(np.array(last_caps)).view(-1, 1))

    def train(self, train_loader, val_loader=None, epochs=100, patience=15):
        self.model.to(self.device)
        print(f"训练设备: {self.device}")
        print(f"物理约束: {'启用' if self.use_physics else '关闭'}")
        print(f"学习率调度: {'启用(CosineAnnealing)' if self.use_scheduler else '关闭'}")

        best_loss = float('inf')
        wait_counter = 0
        best_model_state = None

        for epoch in range(epochs):
            self.model.train()
            total_loss = 0
            for batch_x, batch_y, batch_last_cap in train_loader:
                batch_x, batch_y = batch_x.to(self.device), batch_y.to(self.device)
                batch_last_cap = batch_last_cap.to(self.device)

                self.optimizer.zero_grad()
                outputs = self.model(batch_x)

                if isinstance(outputs, tuple):
                    pred = outputs[0]
                    trend = outputs[1] if len(outputs) > 1 else None
                else:
                    pred = outputs
                    trend = None

                data_loss = self.criterion(pred, batch_y)

                if self.use_physics and trend is not None:
                    physics_loss = self.model.get_physics_loss(trend, batch_last_cap)
                    loss = data_loss + physics_loss
                else:
                    loss = data_loss

                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                self.optimizer.step()
                total_loss += loss.item()

            if self.use_scheduler and self.scheduler is not None:
                self.scheduler.step()
                current_lr = self.scheduler.get_last_lr()[0]
            else:
                current_lr = self.optimizer.param_groups[0]['lr']

            avg_loss = total_loss / len(train_loader)
            if (epoch + 1) % 50 == 0:
                print(f"Epoch [{epoch + 1}/{epochs}], Loss: {avg_loss:.6f}, LR: {current_lr:.6f}")

                if self.use_physics and hasattr(self.model, 'alpha'):
                    with torch.no_grad():
                        sample_batch = next(iter(train_loader))
                        sample_x, sample_y, sample_cap = [s.to(self.device) for s in sample_batch]
                        outputs = self.model(sample_x)
                        if isinstance(outputs, tuple):
                            sample_trend = outputs[1]
                            sample_physics_loss = self.model.get_physics_loss(sample_trend, sample_cap)
                            sample_data_loss = self.criterion(outputs[0], sample_y)
                            physics_ratio = sample_physics_loss.item() / (
                                    sample_data_loss.item() + sample_physics_loss.item() + 1e-8)
                            print(f"   📊 物理损失占比: {physics_ratio:.2%} | 物理损失值: {sample_physics_loss.item():.6f}")

            if avg_loss < best_loss - 1e-4:
                best_loss = avg_loss
                wait_counter = 0
                best_model_state = {k: v.clone() for k, v in self.model.state_dict().items()}
            else:
                wait_counter += 1
                if wait_counter >= patience:
                    print(f"\n⏹️ 早停触发于 Epoch {epoch + 1} (最佳Loss: {best_loss:.6f})")
                    if best_model_state:
                        self.model.load_state_dict(best_model_state)
                    break

        print(f"\n✅ 训练完成，最终 Loss: {best_loss:.6f}")
