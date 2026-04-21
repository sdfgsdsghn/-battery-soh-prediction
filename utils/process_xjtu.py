
import pandas as pd
import numpy as np
import os


def process_xjtu_data(raw_dir, output_csv, limit_batteries=None):
    """
    将 XJTU 原始数据转换为项目标准的 12 维格式

    参数:
        raw_dir: 原始数据文件夹路径
        output_csv: 输出文件路径
        limit_batteries: 限制处理的电池数量（None表示全部处理）
    """
    print("正在读取 XJTU 原始数据...")

    all_data = []
    file_list = sorted(os.listdir(raw_dir))

    # 如果指定了限制数量，只取前几个文件
    if limit_batteries is not None:
        file_list = file_list[:limit_batteries]
        print(f"📊 只处理前 {limit_batteries} 个电池\n")

    for filename in file_list:
        if not filename.endswith('.csv'):
            continue

        file_path = os.path.join(raw_dir, filename)
        df = pd.read_csv(file_path)
        # 【新增】手动生成 cycle 列（因为原始数据没给）
        df['cycle'] = range(1, len(df) + 1)

        # 1. 核心列映射（XJTU 列名直接对应）
        df['capacity'] = df['capacity']
        df['v_mean'] = df['voltage mean']
        df['i_mean'] = df['current mean']
        df['discharge_time'] = df['CC charge time']
        df['v_drop_rate'] = df['voltage slope']
        df['battery_id'] = filename.replace('.csv', '')

        # 2. 补齐缺失列（XJTU 原始数据没有的，用合理值填充）
        # v_max: 用平均电压 + 标准差近似
        df['v_max'] = df['voltage mean'] + df['voltage std']
        # temp_max: 电池实验一般在常温，给个固定值 38.0
        df['temp_max'] = 38.0
        # SOH: 初始容量归一化（第一个值作为 100% SOH）
        initial_cap = df['capacity'].iloc[0]
        df['SOH'] = df['capacity'] / initial_cap

        # 3. 计算额外的 4 个特征（保持和 NASA 数据逻辑一致）
        df['v_std'] = df['voltage std']
        df['i_std'] = df['current std']
        df['cap_change_rate'] = df['capacity'].diff().fillna(0)
        df['internal_resistance'] = (df['v_max'] - df['v_mean']) / df['i_mean'].abs()
        df['internal_resistance'] = df['internal_resistance'].replace([np.inf, -np.inf], 0)

        # 4. 筛选我们需要的 12 列（按顺序排列）
        target_cols = [
            'cycle', 'capacity', 'v_mean', 'v_max', 'i_mean', 'temp_max',
            'discharge_time', 'v_drop_rate', 'SOH', 'v_std', 'i_std',
            'cap_change_rate', 'internal_resistance', 'battery_id'
        ]
        df = df[target_cols]

        all_data.append(df)
        print(f"   ✅ 已处理：{filename} ({len(df)} 行)")

    # 5. 合并并保存
    final_df = pd.concat(all_data, ignore_index=True)
    final_df.to_csv(output_csv, index=False)
    print(f"\n💾 保存成功：{output_csv}")
    print(f"📊 总样本数：{len(final_df)}")
    return final_df


if __name__ == "__main__":
    # 自动定位项目路径
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)

    # 输入输出路径
    raw_dir = os.path.join(project_root, 'data', 'raw', 'XJTU data')

    # 选择输出文件（根据是否限制电池数量）
    output_file = os.path.join(project_root, 'data', 'processed', 'xjtu_12feat.csv')

    # 检查原始文件夹是否存在
    if not os.path.exists(raw_dir):
        print(f"❌ 找不到原始数据文件夹：{raw_dir}")
    else:
        # 全部处理
        process_xjtu_data(raw_dir, output_file)

        #或者只处理前 5 个电池（取消下面注释即可）
        output_5bat = os.path.join(project_root, 'data', 'processed', 'xjtu_5batteries.csv')
        process_xjtu_data(raw_dir, output_5bat, limit_batteries=5)
