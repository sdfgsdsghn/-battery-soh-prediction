import scipy.io
import pandas as pd
import numpy as np
import os
from scipy.stats import skew, kurtosis
from scipy import signal
from scipy.integrate import trapezoid


def extract_16_features_from_mat(mat_path, save_dir='data/processed'):
    current_dir = os.path.dirname(os.path.abspath(__file__))
    if os.path.basename(current_dir) == 'utils':
        project_root = os.path.dirname(current_dir)
    else:
        project_root = current_dir

    if not os.path.isabs(mat_path):
        mat_path = os.path.join(project_root, mat_path)
    if not os.path.isabs(save_dir):
        save_dir = os.path.join(project_root, save_dir)
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    print(f"📂 正在读取: {mat_path}")
    if not os.path.exists(mat_path):
        print(f"❌ 文件不存在！请确认路径正确")
        return None

    mat = scipy.io.loadmat(mat_path)
    name = os.path.basename(mat_path).split('.')[0]
    data = mat[name][0, 0]['cycle'][0]

    charge_records = []
    discharge_caps = []
    cycle_idx = 1

    for i in range(len(data)):
        cycle_type = data[i]['type'][0]

        # ===== 提取充电特征 =====
        if cycle_type == 'charge':
            row = {}
            row['cycle'] = cycle_idx

            v_measured = data[i]['data'][0, 0]['Voltage_measured'][0]
            current_measured = data[i]['data'][0, 0]['Current_measured'][0]
            temp_measured = data[i]['data'][0, 0]['Temperature_measured'][0]
            time = data[i]['data'][0, 0]['Time'][0]

            row['v_mean'] = np.mean(v_measured)
            row['v_std'] = np.std(v_measured)
            row['v_skew'] = skew(v_measured)
            row['v_kurt'] = kurtosis(v_measured)

            row['i_mean'] = np.mean(current_measured)
            row['i_std'] = np.std(current_measured)
            row['i_skew'] = skew(current_measured)
            row['i_kurt'] = kurtosis(current_measured)

            row['temp_mean'] = np.mean(temp_measured)
            row['temp_std'] = np.std(temp_measured)

            row['charge_time'] = time[-1] - time[0]
            row['charge_capacity'] = trapezoid(current_measured, time)

            if len(v_measured) > 10:
                v_slope = np.polyfit(time[:len(v_measured) // 2], v_measured[:len(v_measured) // 2], 1)[0]
                i_slope = np.polyfit(time[:len(current_measured) // 2], current_measured[:len(current_measured) // 2], 1)[0]
            else:
                v_slope = 0
                i_slope = 0
            row['v_slope'] = v_slope
            row['i_slope'] = i_slope

            def calc_curve_entropy(signal_data):
                if len(signal_data) < 2:
                    return 0
                f, Pxx = signal.welch(signal_data, fs=1.0, nperseg=min(32, len(signal_data)))
                Pxx_norm = Pxx / (Pxx.sum() + 1e-10)
                entropy = -np.sum(Pxx_norm * np.log2(Pxx_norm + 1e-10))
                return entropy

            row['v_entropy'] = calc_curve_entropy(v_measured)
            row['i_entropy'] = calc_curve_entropy(current_measured)

            charge_records.append(row)
            cycle_idx += 1

        # ===== 提取放电容量（真实SOH目标）=====
        elif cycle_type == 'discharge':
            try:
                cap = float(data[i]['data'][0, 0]['Capacity'][0][0])
                discharge_caps.append(cap)
            except:
                discharge_caps.append(np.nan)

    df = pd.DataFrame(charge_records)

    # 对齐充放电循环数
    min_len = min(len(df), len(discharge_caps))
    df = df.iloc[:min_len].copy()
    caps = discharge_caps[:min_len]

    print(f"   充电循环数: {len(charge_records)} | 放电循环数: {len(discharge_caps)} | 对齐后: {min_len}")

    # ===== 关键：加入discharge capacity作为SOH预测目标 =====
    df['capacity'] = caps                                    # 放电容量（Ah），约1.8Ah
    df['SOH'] = df['capacity'] / df['capacity'].iloc[0]    # SOH = 当前/初始

    print(f"   ✅ capacity范围: {df['capacity'].min():.4f} ~ {df['capacity'].max():.4f} Ah")
    print(f"   ✅ SOH范围: {df['SOH'].min():.4f} ~ {df['SOH'].max():.4f}")

    save_path = os.path.join(save_dir, f"{name}_16feat.csv")
    df.to_csv(save_path, index=False)
    print(f"✅ 已保存至: {save_path} (共{len(df)}个循环，{len(df.columns)}列)")
    return df


if __name__ == "__main__":
    battery_files = ['B0005.mat', 'B0006.mat', 'B0007.mat', 'B0018.mat']

    all_dfs = []
    for file_name in battery_files:
        full_path = os.path.join('data/raw/NASA data', file_name)
        df = extract_16_features_from_mat(full_path, save_dir='data/processed')
        if df is not None:
            name = file_name.split('.')[0]
            df['battery_id'] = name
            all_dfs.append(df)

    if all_dfs:
        combined = pd.concat(all_dfs, axis=0, ignore_index=True)
        output_path = 'data/processed/train_all_16feat.csv'
        combined.to_csv(output_path, index=False)
        print(f"\n{'='*50}")
        print(f"✅ 合并完成！总行数: {len(combined)}")
        print(f"列索引对照:")
        for i, col in enumerate(combined.columns):
            print(f"  [{i}] {col}")
