import pandas as pd
import numpy as np
import os
import glob


def process_calce_data(raw_dir, output_csv, limit_batteries=None):
    """
    将 CALCE 原始数据转换为项目标准的 12 维格式
    
    参数:
        raw_dir: 原始数据文件夹路径
        output_csv: 输出文件路径
        limit_batteries: 限制处理的电池数量（None表示全部处理）
    """
    print("=" * 60)
    print(" 正在读取 CALCE 原始数据...")
    print("=" * 60)
    
    all_data = []
    
    # 支持 .csv 和 .xlsx 两种格式
    file_patterns = ['*.csv', '*.xlsx', '*.xls']
    file_list = []
    for pattern in file_patterns:
        file_list.extend(glob.glob(os.path.join(raw_dir, pattern)))
    file_list = sorted(file_list)
    
    if not file_list:
        print(f"❌ 在 {raw_dir} 中未找到任何 .csv/.xlsx 文件")
        return None
    
    # 如果指定了限制数量，只取前几个文件
    if limit_batteries is not None:
        file_list = file_list[:limit_batteries]
        print(f"📊 只处理前 {limit_batteries} 个电池\n")
    
    for file_path in file_list:
        filename = os.path.basename(file_path)
        
        # 读取文件（自动识别 csv/xlsx）
        if filename.endswith('.csv'):
            df = pd.read_csv(file_path)
        else:
            df = pd.read_excel(file_path)
        
        print(f"\n📄 处理文件: {filename}")
        print(f"   原始列名: {list(df.columns)[:10]}...")  # 打印前10列看看
        print(f"   原始行数: {len(df)}")
        
        # 【关键】根据 CALCE 实际列名做映射
        # CALCE 常见列名（需要根据实际文件调整）：
        # 'Cycle_Index', 'Discharge_Capacity', 'Voltage', 'Current', 'Temperature', 'Time'
        
        # 自动检测列名并映射
        col_mapping = {}
        for col in df.columns:
            col_lower = col.lower().replace(' ', '_').replace('-', '_')
            if 'cycle' in col_lower or 'index' in col_lower:
                col_mapping['cycle'] = col
            elif 'discharge_cap' in col_lower or 'capacity' in col_lower:
                col_mapping['capacity'] = col
            elif 'voltage' in col_lower and 'mean' not in col_lower:
                col_mapping['voltage'] = col
            elif 'current' in col_lower:
                col_mapping['current'] = col
            elif 'temp' in col_lower:
                col_mapping['temperature'] = col
            elif 'time' in col_lower:
                col_mapping['time'] = col
        
        print(f"   检测到的列映射: {col_mapping}")
        
        # 构建新 DataFrame
        new_df = pd.DataFrame()
        
        # cycle 列
        if 'cycle' in col_mapping:
            new_df['cycle'] = df[col_mapping['cycle']].astype(int)
        else:
            new_df['cycle'] = range(1, len(df) + 1)
        
        # capacity 列（放电容量）
        if 'capacity' in col_mapping:
            new_df['capacity'] = df[col_mapping['capacity']].astype(float)
        else:
            print(f"   ⚠️  未找到容量列，跳过此文件")
            continue
        
        # voltage mean
        if 'voltage' in col_mapping:
            new_df['v_mean'] = df[col_mapping['voltage']].astype(float)
        else:
            new_df['v_mean'] = 3.7  # 默认值
        
        # v_max（用 v_mean + 0.1 近似）
        new_df['v_max'] = new_df['v_mean'] + 0.1
        
        # current mean
        if 'current' in col_mapping:
            new_df['i_mean'] = df[col_mapping['current']].astype(float).abs()
        else:
            new_df['i_mean'] = 1.0  # 默认值
        
        # temp_max
        if 'temperature' in col_mapping:
            new_df['temp_max'] = df[col_mapping['temperature']].astype(float)
        else:
            new_df['temp_max'] = 25.0  # 常温
        
        # discharge_time（放电时间）
        if 'time' in col_mapping:
            new_df['discharge_time'] = df[col_mapping['time']].astype(float)
        else:
            new_df['discharge_time'] = 3600  # 默认1小时
        
        # v_drop_rate（电压跌落率）
        new_df['v_drop_rate'] = (new_df['v_max'] - new_df['v_mean']) / new_df['discharge_time']
        
        # battery_id
        battery_id = filename.replace('.csv', '').replace('.xlsx', '').replace('.xls', '')
        new_df['battery_id'] = battery_id
        
        # SOH（健康状态）
        initial_cap = new_df['capacity'].iloc[0]
        new_df['SOH'] = new_df['capacity'] / initial_cap
        
        # 额外特征
        new_df['v_std'] = 0.05  # 电压标准差（CALCE 数据通常较平稳）
        new_df['i_std'] = 0.01  # 电流标准差
        new_df['cap_change_rate'] = new_df['capacity'].diff().fillna(0)
        new_df['internal_resistance'] = (new_df['v_max'] - new_df['v_mean']) / new_df['i_mean'].abs()
        new_df['internal_resistance'] = new_df['internal_resistance'].replace([np.inf, -np.inf], 0)
        
        # 筛选目标列
        target_cols = [
            'cycle', 'battery_id', 'capacity', 'v_mean', 'v_max', 'i_mean', 'temp_max',
            'discharge_time', 'v_drop_rate', 'SOH', 'v_std', 'i_std',
            'cap_change_rate', 'internal_resistance'
        ]
        new_df = new_df[target_cols]
        
        all_data.append(new_df)
        print(f"   ✅ 已处理：{filename} ({len(new_df)} 行)")
    
    if not all_data:
        print("❌ 没有成功处理任何文件")
        return None
    
    # 合并并保存
    final_df = pd.concat(all_data, ignore_index=True)
    final_df.to_csv(output_csv, index=False)
    
    print(f"\n{'=' * 60}")
    print(f"💾 保存成功：{output_csv}")
    print(f"📊 总样本数：{len(final_df)}")
    print(f"📊 电池数量：{final_df['battery_id'].nunique()}")
    print(f"📊 列数：{len(final_df.columns)}")
    print(f"{'=' * 60}")
    
    return final_df


if __name__ == "__main__":
    # 自动定位项目路径
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)
    
    # 输入输出路径
    raw_dir = os.path.join(project_root, 'data', 'raw', 'CALCE data')
    output_file = os.path.join(project_root, 'data', 'processed', 'calce_12feat.csv')
    
    # 检查原始文件夹是否存在
    if not os.path.exists(raw_dir):
        print(f"❌ 找不到原始数据文件夹：{raw_dir}")
        print(f"   请先在 data/raw/ 下创建 'CALCE data' 文件夹，并放入 CS2 系列数据文件")
    else:
        # 全部处理
        process_calce_data(raw_dir, output_file)
        
        # 或者只处理前 3 个电池（取消下面注释即可）
        # output_3bat = os.path.join(project_root, 'data', 'processed', 'calce_3batteries.csv')
        # process_calce_data(raw_dir, output_3bat, limit_batteries=3)
