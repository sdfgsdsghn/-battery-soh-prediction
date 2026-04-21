import pandas as pd
import numpy as np
import os


def add_battery_features(input_csv, output_csv):
    """
    为电池数据增加 4 个新特征，从 8 维扩展到 12 维
    """
    print("📖 正在读取原始数据...")
    df = pd.read_csv(input_csv)

    print("🔧 正在计算新特征...")

    # 1. v_std: 电压标准差（反映电压波动大小）
    df['v_std'] = df['v_max'] - df['v_mean']

    # 2. i_std: 电流标准差（反映电流波动）
    df['i_std'] = df['i_mean'].rolling(window=3, min_periods=1).std().fillna(0)

    # 3. cap_change_rate: 容量变化率（捕捉突然衰减）
    df['cap_change_rate'] = df['capacity'].diff().fillna(0)

    # 4. internal_resistance: 内阻估计值
    df['internal_resistance'] = (df['v_max'] - df['v_mean']) / df['i_mean'].abs()
    df['internal_resistance'] = df['internal_resistance'].replace([np.inf, -np.inf], 0)

    print(f"✅ 特征扩展完成！当前列数：{len(df.columns)}")
    print(f"   新增特征：v_std, i_std, cap_change_rate, internal_resistance")

    df.to_csv(output_csv, index=False)
    print(f"💾 已保存到：{output_csv}")
    return df


if __name__ == "__main__":
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)

    input_file = os.path.join(project_root, 'data', 'processed', 'train_all.csv')
    output_file = os.path.join(project_root, 'data', 'processed', 'train_all_12feat.csv')

    add_battery_features(input_file, output_file)
