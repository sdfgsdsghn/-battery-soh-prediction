import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import scipy.io
import os
from soc import BatteryEKF

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False


def load_nasa_discharge_cycle(mat_path, cycle_number):
    """
    从NASA .mat文件中提取单次放电循环的秒级数据

    参数:
        mat_path: .mat文件路径
        cycle_number: 循环编号（第几次放电）

    返回:
        discharge_idx: 放电循环索引
        time_sec: 时间序列（秒）
        voltage: 电压序列（V）
        current: 电流序列（A）
        temperature: 温度序列（°C）
        capacity: 放电容量（Ah）
    """
    # 加载.mat文件
    battery_id = os.path.basename(mat_path).split('.')[0]
    mat = scipy.io.loadmat(mat_path)
    data = mat[battery_id][0, 0]['cycle'][0]

    # 找到第cycle_number次放电循环
    discharge_count = 0
    discharge_idx = -1

    for i in range(len(data)):
        if data[i]['type'][0] == 'discharge':
            discharge_count += 1
            if discharge_count == cycle_number:
                discharge_idx = i
                break

    if discharge_idx == -1:
        raise ValueError(f"未找到第{cycle_number}次放电循环")

    # 提取秒级数据
    cycle_data = data[discharge_idx]['data'][0, 0]
    time_sec = cycle_data['Time'][0]
    voltage = cycle_data['Voltage_measured'][0]
    current = cycle_data['Current_measured'][0]
    temperature = cycle_data['Temperature_measured'][0]
    capacity = cycle_data['Capacity'][0][0]

    return discharge_idx, time_sec, voltage, current, temperature, capacity


def get_ocv_soc_table():
    # 针对NASA B0005 (18650 钴酸锂) 的OCV-SOC关系
    soc_array = np.array([0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30,
                          0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 0.95, 1.0])
    ocv_array = np.array([2.80, 3.00, 3.20, 3.35, 3.45, 3.52, 3.57,
                          3.63, 3.68, 3.73, 3.80, 3.90, 4.05, 4.14, 4.20])
    return soc_array, ocv_array



def ocv_interpolation(soc, soc_array, ocv_array):
    """
    OCV-SOC插值函数

    参数:
        soc: 当前SOC值
        soc_array: SOC查表数组
        ocv_array: OCV查表数组

    返回:
        ocv: 对应的开路电压
    """
    soc = np.clip(soc, 0, 1)
    return np.interp(soc, soc_array, ocv_array)


def estimate_soc_single_cycle(time_sec, voltage, current, capacity_total, dt_sample):
    """
    对单次放电循环进行EKF SOC估算
    """
    # 【关键修改 1】强制展平数据，防止 (1, N) 形状导致循环不执行
    current = np.asarray(current).ravel()
    voltage = np.asarray(voltage).ravel()
    time_sec = np.asarray(time_sec).ravel()

    # 1. 获取OCV-SOC表
    soc_array, ocv_array = get_ocv_soc_table()
    ocv_func = lambda s: ocv_interpolation(s, soc_array, ocv_array)

    # 2. 初始化EKF
    ekf = BatteryEKF(
        Q_total=capacity_total,
        R0=0.05,
        R1=0.03,
        C1=1000,
        dt=dt_sample
    )
    ekf.x[0, 0] = 1.0# 初始SOC=100%

    # 3. 计算真实SOC（安时积分法）
    n_samples = len(current)
    soc_true = np.ones(n_samples)  # 初始SOC=100%

    # 打印调试信息
    print(f"   调试：电流均值={np.mean(current):.3f}A, 采样点数={n_samples}")

    for k in range(1, n_samples):
        # 【关键修改 2】NASA放电电流为负，直接相乘即为SOC减少量
        # delta = I * dt / (3600 * Q)
        # 例如：-2A * 1s / 3600 / 1.8Ah = -0.0003 (SOC减少)
        delta_soc = current[k] * dt_sample / (3600 * capacity_total)
        soc_true[k] = soc_true[k - 1] + delta_soc

    # 限制SOC在0-1之间
    soc_true = np.clip(soc_true, 0, 1)

    # 4. EKF估算SOC
    soc_estimated = []

    for k in range(n_samples):
        I = current[k]
        V_meas = voltage[k]

        # 预测
        ekf.predict(I)

        # 更新
        soc = ekf.update(V_meas, I, ocv_func)
        soc_estimated.append(soc)

    soc_estimated = np.array(soc_estimated)

    return soc_estimated, soc_true


def plot_single_cycle_results(time_sec, voltage, current, soc_true, soc_estimated, cycle_num, battery_name):
    """
    绘制单次放电循环的SOC估算结果

    参数:
        time_sec: 时间序列
        voltage: 电压序列
        current: 电流序列
        soc_true: 真实SOC
        soc_estimated: EKF估算SOC
        cycle_num: 循环编号
        battery_name: 电池名称
    """
    fig, axes = plt.subplots(3, 1, figsize=(12, 10))

    # 图1: SOC对比
    ax1 = axes[0]
    ax1.plot(time_sec / 3600, soc_true * 100, 'b-', linewidth=2, label='真实SOC (安时积分)')
    ax1.plot(time_sec / 3600, soc_estimated * 100, 'r--', linewidth=2, label='EKF估算SOC')
    ax1.set_xlabel('时间 (小时)', fontsize=11)
    ax1.set_ylabel('SOC (%)', fontsize=11)
    ax1.set_title(f'{battery_name} 第{cycle_num}次放电循环 - SOC估算对比', fontsize=13, fontweight='bold')
    ax1.legend(loc='best', fontsize=10)
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim([0, 105])

    # 误差统计
    error = np.abs(soc_true - soc_estimated)
    mae = np.mean(error) * 100
    rmse = np.sqrt(np.mean(error ** 2)) * 100
    max_error = np.max(error) * 100

    ax1.text(0.02, 0.95, f'MAE: {mae:.2f}%\nRMSE: {rmse:.2f}%\nMax: {max_error:.2f}%',
             transform=ax1.transAxes, fontsize=9,
             verticalalignment='top',
             bbox=dict(boxstyle='round,pad=0.5', facecolor='yellow', alpha=0.5))

    # 图2: SOC估算误差
    ax2 = axes[1]
    ax2.plot(time_sec / 3600, error * 100, 'g-', linewidth=1.5)
    ax2.fill_between(time_sec / 3600, 0, error * 100, alpha=0.3, color='green')
    ax2.set_xlabel('时间 (小时)', fontsize=11)
    ax2.set_ylabel('绝对误差 (%)', fontsize=11)
    ax2.set_title('SOC估算误差变化', fontsize=13, fontweight='bold')
    ax2.grid(True, alpha=0.3)

    # 图3: 电压和电流曲线
    ax3 = axes[2]
    ax3_twin = ax3.twinx()

    line1 = ax3.plot(time_sec / 3600, voltage, 'b-', linewidth=2, label='端电压 (V)')
    ax3.set_xlabel('时间 (小时)', fontsize=11)
    ax3.set_ylabel('电压 (V)', fontsize=11, color='b')
    ax3.tick_params(axis='y', labelcolor='b')

    line2 = ax3_twin.plot(time_sec / 3600, current, 'r--', linewidth=2, label='电流 (A)')
    ax3_twin.set_ylabel('电流 (A)', fontsize=11, color='r')
    ax3_twin.tick_params(axis='y', labelcolor='r')

    ax3.set_title('放电过程电压电流曲线', fontsize=13, fontweight='bold')
    ax3.grid(True, alpha=0.3)

    lines = line1 + line2
    labels = [l.get_label() for l in lines]
    ax3.legend(lines, labels, loc='best', fontsize=10)

    plt.tight_layout()
    output_path = f'result/{battery_name}_cycle{cycle_num}_soc.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✅ 结果图已保存至: {output_path}")
    plt.show()


def print_summary(soc_true, soc_estimated, cycle_num, battery_name, capacity):
    """
    打印SOC估算总结
    """
    error = np.abs(soc_true - soc_estimated)

    print("\n" + "=" * 70)
    print(f"{battery_name} 第{cycle_num}次放电循环 - SOC估算总结")
    print("=" * 70)
    print(f"电池容量:              {capacity:.4f} Ah")
    print(f"采样点数:              {len(soc_true)}")
    print(f"放电时长:              {(len(soc_true) - 1):.0f} 秒")
    print("-" * 70)
    print(f"SOC估算误差统计:")
    print(f"  平均绝对误差(MAE):    {np.mean(error) * 100:.4f} %")
    print(f"  均方根误差(RMSE):     {np.sqrt(np.mean(error ** 2)) * 100:.4f} %")
    print(f"  最大误差:             {np.max(error) * 100:.4f} %")
    print(f"  最小误差:             {np.min(error) * 100:.4f} %")
    print("=" * 70)


if __name__ == "__main__":
    # 选择电池和循环
    battery_name = 'B0005'
    mat_file = f'data/raw/NASA data/{battery_name}.mat'
    cycle_number = 5  # 选择第5次放电循环

    print(f"正在加载 {battery_name} 第{cycle_number}次放电循环数据...")

    # 1. 提取秒级数据
    discharge_idx, time_sec, voltage, current, temperature, capacity = \
        load_nasa_discharge_cycle(mat_file, cycle_number)

    print(f"✅ 数据加载成功！")
    print(f"   放电容量: {capacity:.4f} Ah")
    print(f"   采样点数: {len(time_sec)}")
    print(f"   放电时长: {time_sec[-1]:.1f} 秒")
    print(f"   电压范围: {voltage.min():.3f}V - {voltage.max():.3f}V")
    print(f"   电流范围: {current.min():.3f}A - {current.max():.3f}A")

    # 2. 估算采样间隔
    dt_sample = np.mean(np.diff(time_sec))
    print(f"   采样间隔: {dt_sample:.2f} 秒")

    # 3. 执行EKF SOC估算
    print("\n正在进行EKF SOC估算...")
    soc_estimated, soc_true = estimate_soc_single_cycle(
        time_sec, voltage, current, capacity, dt_sample
    )

    # 4. 绘制结果
    print("\n正在生成可视化图表...")
    plot_single_cycle_results(time_sec, voltage, current, soc_true, soc_estimated, cycle_number, battery_name)

    # 5. 打印总结
    print_summary(soc_true, soc_estimated, cycle_number, battery_name, capacity)