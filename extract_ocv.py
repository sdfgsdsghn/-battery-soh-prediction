import scipy.io
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False


def extract_ocv_from_discharge(mat_path, battery_name='B0005',
                               nominal_capacity=2.0, R0=0.05):
    """
    从放电过程提取OCV-SOC数据（内阻补偿法）

    原理：OCV = V_terminal + I*R0
    直接用放电过程中的数据，通过内阻压降补偿来估算OCV

    参数:
        mat_path: .mat文件路径
        battery_name: 电池名称
        nominal_capacity: 额定容量(Ah)
        R0: 欧姆内阻(Ω)

    返回:
        soc_values: SOC数组
        ocv_values: OCV数组
    """
    print(f"\n正在加载 {battery_name} 数据...")
    mat = scipy.io.loadmat(mat_path)
    data = mat[battery_name][0, 0]['cycle'][0]

    all_soc = []
    all_ocv = []

    discharge_count = 0
    print("开始处理放电循环...")

    for cycle_idx in range(len(data)):
        if data[cycle_idx]['type'][0] != 'discharge':
            continue
        discharge_count += 1
        # 只用前20次放电，电池还比较新
        if discharge_count > 20:
            break

        try:
            cycle_data = data[cycle_idx]['data'][0, 0]
            time = np.asarray(cycle_data['Time'][0]).ravel()
            current = np.asarray(cycle_data['Current_measured'][0]).ravel()
            voltage = np.asarray(cycle_data['Voltage_measured'][0]).ravel()
            capacity = cycle_data['Capacity'][0][0]
        except:
            continue

        dt = np.mean(np.diff(time)) if len(time) > 1 else 1.0

        # 逐点计算SOC（从满电开始）
        soc_trace = np.zeros(len(current))
        soc_trace[0] = 1.0
        for k in range(1, len(current)):
            delta = current[k] * dt / (3600 * nominal_capacity)
            soc_trace[k] = np.clip(soc_trace[k - 1] + delta, 0, 1)

        # OCV补偿：端电压 + 内阻压降
        # NASA放电电流为负，所以用 abs(current)
        ocv_trace = voltage + R0 * np.abs(current)

        # 每隔50个点取一个，避免数据太密集
        idx = np.arange(0, len(soc_trace), 10)
        all_soc.extend(soc_trace[idx].tolist())
        all_ocv.extend(ocv_trace[idx].tolist())

    if len(all_soc) == 0:
        raise ValueError("未能提取到有效的OCV数据点！")

    all_soc = np.array(all_soc)
    all_ocv = np.array(all_ocv)

    # 过滤合理范围
    mask = (all_soc >= 0.15) & (all_soc <= 0.95) & \
           (all_ocv >= 3.2) & (all_ocv <= 4.35)

    sort_idx = np.argsort(all_soc[mask])
    soc_values = all_soc[mask][sort_idx]
    ocv_values = all_ocv[mask][sort_idx]

    print(f"✅ 成功提取 {len(soc_values)} 个OCV数据点")
    print(f"   SOC范围: {soc_values.min():.3f} - {soc_values.max():.3f}")
    print(f"   OCV范围: {ocv_values.min():.3f}V - {ocv_values.max():.3f}V")

    return soc_values, ocv_values


def fit_ocv_soc_curve(soc_values, ocv_values, n_points=100):
    """
    使用分段线性插值和平滑拟合OCV-SOC曲线

    参数:
        soc_values: 原始SOC数据点
        ocv_values: 原始OCV数据点
        n_points: 拟合曲线的点数

    返回:
        soc_fine: 精细的SOC数组 (0-1, n_points个点)
        ocv_fine: 对应的OCV数组
        None: 占位符（保持接口一致）
    """
    # 把数据按SOC分成20个区间取均值，去掉噪声
    bins = np.linspace(0, 1, 31)
    soc_binned, ocv_binned = [], []
    for i in range(len(bins) - 1):
        mask = (soc_values >= bins[i]) & (soc_values < bins[i + 1])
        if np.sum(mask) >= 2:
            soc_binned.append(np.mean(soc_values[mask]))
            ocv_binned.append(np.mean(ocv_values[mask]))

    soc_binned = np.array(soc_binned)
    ocv_binned = np.array(ocv_binned)

    # 分段线性插值
    soc_fine = np.linspace(soc_binned.min(), soc_binned.max(), n_points)
    ocv_fine = np.interp(soc_fine, soc_binned, ocv_binned)
    ocv_fine = np.clip(ocv_fine, 2.5, 4.25)

    print(f"✅ 曲线拟合完成 (分箱平均 + 线性插值)")

    return soc_fine, ocv_fine, None


def save_ocv_table(soc_values, ocv_values, output_path='data/processed/B0005_ocv_table.csv'):
    """
    保存OCV-SOC表到CSV文件
    """
    df = pd.DataFrame({
        'SOC': soc_values,
        'OCV_V': ocv_values
    })

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"✅ OCV-SOC表已保存至: {output_path}")

    return output_path


def plot_ocv_extraction(soc_raw, ocv_raw, soc_fine, ocv_fine, battery_name='B0005'):
    """
    可视化OCV-SOC曲线提取结果
    """
    plt.figure(figsize=(10, 6))

    # 绘制原始数据点
    plt.scatter(soc_raw, ocv_raw, c='blue', s=10, alpha=0.3,
                label='Extracted Points', zorder=5)

    # 绘制拟合曲线
    plt.plot(soc_fine, ocv_fine, 'r-', linewidth=2.5,
             label='Fitted OCV-SOC Curve', zorder=10)

    plt.xlabel('SOC (State of Charge)', fontsize=12)
    plt.ylabel('OCV (Open Circuit Voltage, V)', fontsize=12)
    plt.title(f'{battery_name} Real OCV-SOC Characteristic Curve',
              fontsize=14, fontweight='bold')
    plt.legend(loc='best', fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.xlim([-0.05, 1.05])
    plt.ylim([2.0, 4.5])

    # 添加统计信息
    mae_fit = np.mean(np.abs(np.interp(soc_raw, soc_fine, ocv_fine) - ocv_raw))
    plt.text(0.02, 0.95, f'Fit MAE: {mae_fit:.4f} V\nPoints: {len(soc_raw)}',
             transform=plt.gca().transAxes, fontsize=10,
             verticalalignment='top',
             bbox=dict(boxstyle='round,pad=0.5', facecolor='lightyellow', alpha=0.8))

    plt.tight_layout()
    output_path = f'result/{battery_name}_ocv_curve.png'
    os.makedirs('result', exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✅ OCV曲线图已保存至: {output_path}")
    plt.show()


def generate_python_code_for_socpy(soc_fine, ocv_fine):
    """
    生成可以直接替换到socprint.py中的Python代码
    """
    print("\n" + "=" * 70)
    print("请复制以下代码替换 socprint.py 中的 get_ocv_soc_table() 函数:")
    print("=" * 70)

    # 采样成15个点（便于阅读）
    sample_indices = np.linspace(0, len(soc_fine) - 1, 15, dtype=int)
    soc_sampled = soc_fine[sample_indices]
    ocv_sampled = ocv_fine[sample_indices]

    print("\ndef get_ocv_soc_table():")
    print('    """B0005真实OCV-SOC曲线（从NASA数据提取，内阻补偿法）"""')
    print(f"    soc_array = np.array({np.round(soc_sampled, 4).tolist()})")
    print(f"    ocv_array = np.array({np.round(ocv_sampled, 4).tolist()})")
    print("    return soc_array, ocv_array")
    print("=" * 70)


if __name__ == "__main__":
    # 配置
    battery_name = 'B0005'
    mat_file = f'data/raw/NASA data/{battery_name}.mat'

    if not os.path.exists(mat_file):
        print(f"❌ 未找到文件: {mat_file}")
        exit(1)

    print("=" * 70)
    print("🔋 B0005真实OCV-SOC曲线提取工具（内阻补偿法）")
    print("=" * 70)

    # 1. 提取OCV数据
    print("\n步骤1: 从放电过程提取OCV数据点（内阻补偿）...")
    soc_raw, ocv_raw = extract_ocv_from_discharge(mat_file, battery_name,
                                                  nominal_capacity=2.0, R0=0.05)

    # 2. 拟合平滑曲线
    print("\n步骤2: 拟合OCV-SOC曲线...")
    soc_fine, ocv_fine, _ = fit_ocv_soc_curve(soc_raw, ocv_raw, n_points=100)

    # 3. 保存OCV表
    print("\n步骤3: 保存OCV-SOC表...")
    csv_path = save_ocv_table(soc_fine, ocv_fine)

    # 4. 可视化
    print("\n步骤4: 生成可视化图表...")
    plot_ocv_extraction(soc_raw, ocv_raw, soc_fine, ocv_fine, battery_name)

    # 5. 生成Python代码
    print("\n步骤5: 生成Python代码...")
    generate_python_code_for_socpy(soc_fine, ocv_fine)

    print("\n" + "=" * 70)
    print("✅ 全部完成！")
    print("=" * 70)
    print(f"\n下一步操作:")
    print(f"1. 查看生成的图表: result/{battery_name}_ocv_curve.png")
    print(f"2. 复制上面生成的代码到 socprint.py 的 get_ocv_soc_table() 函数")
    print(f"3. 重新运行 socprint.py 验证效果")
    print(f"4. 预期MAE从 ~13% 降至 <5%")
    print("=" * 70)
