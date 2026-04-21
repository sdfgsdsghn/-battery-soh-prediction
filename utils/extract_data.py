import scipy.io
import pandas as pd
import numpy as np
import os


def extract_nasa_to_csv(mat_path, save_dir='data/processed'):
    """解析NASA .mat文件并转为标准CSV"""
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    mat = scipy.io.loadmat(mat_path)
    # 获取电池ID（如 B0005）
    name = os.path.basename(mat_path).split('.')[0]
    # NASA数据嵌套结构较深，这里是标准的提取路径
    data = mat[name][0, 0]['cycle'][0]

    records = []
    cycle_idx = 1

    for i in range(len(data)):
        # 我们只需要 'discharge' (放电) 循环的数据来算 SOH
        if data[i]['type'][0] == 'discharge':
            row = {}
            row['cycle'] = cycle_idx
            # 提取容量 (Capacity) - 这是我们的预测目标
            row['capacity'] = data[i]['data'][0, 0]['Capacity'][0][0]

            # 提取原始序列
            v_measured = data[i]['data'][0, 0]['Voltage_measured'][0]
            current_measured = data[i]['data'][0, 0]['Current_measured'][0]
            temp_measured = data[i]['data'][0, 0]['Temperature_measured'][0]
            time = data[i]['data'][0, 0]['Time'][0]

            # --- 提取你提到的 11/12 维特征 ---
            # 1. 统计特征
            row['v_mean'] = np.mean(v_measured)
            row['v_max'] = np.max(v_measured)
            row['i_mean'] = np.mean(current_measured)
            row['temp_max'] = np.max(temp_measured)

            # 2. 关键退化特征：放电时间 (SOH的核心指标)
            row['discharge_time'] = time[-1]

            # 3. 电压跌落速度 (衡量内阻增加)
            if len(v_measured) > 10:
                row['v_drop_rate'] = (v_measured[0] - v_measured[10]) / time[10]
            else:
                row['v_drop_rate'] = 0

            records.append(row)
            cycle_idx += 1

    df = pd.DataFrame(records)
    # 计算 SOH (当前容量 / 初始容量)
    df['SOH'] = df['capacity'] / df['capacity'].iloc[0]

    save_path = os.path.join(save_dir, f"{name}_standard.csv")
    df.to_csv(save_path, index=False)
    print(f"✅ 数据提取完成！已保存至: {save_path}")
    return df


# 运行提取
if __name__ == "__main__":
    # 定义你要转换的电池列表
    battery_files = ['B0005.mat', 'B0006.mat', 'B0007.mat', 'B0018.mat']

    for file_name in battery_files:
        full_path = os.path.join('data/raw/NASA data', file_name)
        if os.path.exists(full_path):
            extract_nasa_to_csv(full_path, save_dir='data/processed')
        else:
            print(f"⚠️ 未找到文件: {full_path}，请确认文件已放入 data/raw 目录")