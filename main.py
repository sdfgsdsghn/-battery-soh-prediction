import torch
import numpy as np
import os
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['SimHei']  # 指定默认字体为黑体
plt.rcParams['axes.unicode_minus'] = False    # 解决负号'-'显示为方块的问题
from models.dual_branch import OptimizedBatteryNet
from trainer import BatteryTrainer
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from config import cfg
import pandas as pd
from pykalman import KalmanFilter

def run_single_test(exp_cfg, X, y, last_caps, train_loader, input_size, train_size, trainer_obj):
    """
    运行单次实验（根据配置字典动态调整）

    参数:
        exp_cfg: 实验配置字典，包含 name, alpha, color 等
        其他参数与之前相同
    """
    config = {
        'input_size': input_size,
        'hidden_size': 128,
        'alpha': exp_cfg['alpha'],
        'epsilon': cfg.get('epsilon', 0.05)
    }
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = OptimizedBatteryNet(config)
    use_physics = (exp_cfg['alpha'] > 0)
    trainer = BatteryTrainer(model, use_physics=use_physics)
    trainer.scaler = trainer_obj.scaler

    print(f"\n>>> 正在运行实验: {exp_cfg['name']}")
    trainer.train(train_loader, epochs=cfg['epochs'])

    model.eval()
    with torch.no_grad():
        test_input = X[train_size:].to(device)
        outputs = model(test_input)
        pred_gpu = outputs[0] if isinstance(outputs, tuple) else outputs
        pred_norm = pred_gpu.cpu().numpy()

        def denormalize(data_norm):
            dummy = np.zeros((len(data_norm), input_size))
            dummy[:, 0] = data_norm.flatten()
            return trainer.scaler.inverse_transform(dummy)[:, 0]

        return denormalize(pred_norm)


def calculate_metrics(real, pred):
    """计算学术指标"""
    mae = mean_absolute_error(real, pred)
    rmse = np.sqrt(mean_squared_error(real, pred))
    mape = np.mean(np.abs((real - pred) / real)) * 100
    r2 = r2_score(real, pred)
    return mae, rmse, mape, r2


def main():
    print("=" * 60)
    print("🔋 电池 SOH 预测系统")
    print("=" * 60)

    input_size, window_size, batch_size = cfg['input_size'], cfg['window_size'], cfg['batch_size']
    project_root = os.path.dirname(os.path.abspath(__file__))
    data_folder = os.path.join(project_root, 'data', 'processed')

    # 1. 自动获取当前数据集名称
    dataset_name = cfg['dataset_name']
    filename = cfg['dataset_map'].get(dataset_name)

    if not filename:
        raise ValueError(f"不支持的数据集：{dataset_name}，请在 config.py 的 dataset_map 中添加")

    project_root = os.path.dirname(os.path.abspath(__file__))
    data_path = os.path.join(project_root, cfg['data_folder'], filename)

    if not os.path.exists(data_path):
        raise FileNotFoundError(f"找不到文件：{data_path}，请先运行对应的转换脚本")

    print(f"\n📊 正在加载数据集：【{dataset_name}】 -> {filename}")

    data_preparer = BatteryTrainer(None)
    X, y, last_caps = data_preparer.prepare_data(data_path, window_size)

    train_size = int(len(X) * 0.8)

    print(f"✅ 数据加载完成")
    print(f"训练集样本数：{train_size}")
    print(f"测试集样本数：{len(X) - train_size}")

    train_ds = TensorDataset(X[:train_size], y[:train_size], last_caps[:train_size])
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

    # 2. 准备真实值（所有实验共用）
    dummy_real = np.zeros((len(y[train_size:]), input_size))
    dummy_real[:, 0] = y[train_size:].numpy().flatten()
    inv_real = data_preparer.scaler.inverse_transform(dummy_real)[:, 0]

    # 3. 循环执行选中的实验
    print(f"\n🚀 开始消融实验...")
    results = {}  # 存储指标
    predictions = {}  # 存储预测值

    for exp_cfg in cfg['ablation_experiments']:
        # 【新增】自动拼接名称：读取 alpha 值并加到名字后面
        alpha_val = exp_cfg.get('alpha', 0.0)
        full_name = f"{exp_cfg['name']} (α={alpha_val})"

        print(f"\n>>> 正在运行实验: {full_name}")

        pred = run_single_test(exp_cfg, X, y, last_caps, train_loader, input_size, train_size, data_preparer)

        # 【新增】应用卡尔曼滤波平滑
        pred = run_single_test(exp_cfg, X, y, last_caps, train_loader, input_size, train_size, data_preparer)

        pred = run_single_test(exp_cfg, X, y, last_caps, train_loader, input_size, train_size, data_preparer)

        # 【新增】应用卡尔曼滤波平滑（使用pykalman的RTS平滑）
        Q = 0.001  # 过程噪声：容量变化的不确定性
        R = 0.0005  # 测量噪声：原始预测的误差方差

        kf = KalmanFilter(
            transition_matrices=[1],
            observation_matrices=[1],
            initial_state_mean=pred[0],
            initial_state_covariance=1,
            transition_covariance=Q,
            observation_covariance=R
        )

        state_means_smooth, _ = kf.smooth(pred)  # RTS平滑
        pred_smoothed = state_means_smooth.flatten()

        mae, rmse, mape, r2 = calculate_metrics(inv_real, pred_smoothed)

        # 使用拼接后的完整名称保存结果
        results[full_name] = {"MAE": mae, "RMSE": rmse, "MAPE": mape, "R2": r2}
        predictions[full_name] = pred_smoothed

        print(f"   ✅ {full_name} 完成 | MAE: {mae:.4f} | RMSE: {rmse:.4f}")

    # 4. 打印对比表格
    print("\n" + "=" * 80)
    print("🎉 消融实验完成！对比结果：")
    print("=" * 80)
    print(f"{'实验名称':<30} | {'MAE (Ah)':<10} | {'RMSE (Ah)':<10} | {'MAPE (%)':<10} | {'R²':<10}")
    print("-" * 80)
    for name, met in results.items():
        print(f"{name:<30} | {met['MAE']:<10.4f} | {met['RMSE']:<10.4f} | {met['MAPE']:<10.2f}% | {met['R2']:<10.4f}")
    print("=" * 80)

    # 5. 保存结果到 Excel
    result_dir = str(os.path.join(project_root, cfg.get('result_dir', 'result')))
    os.makedirs(result_dir, exist_ok=True)

    res_df = pd.DataFrame(results).T  # 转置为行是实验名
    res_df.to_excel(os.path.join(result_dir, 'metrics_comparison.xlsx'))
    print(f"\n📊 结果已保存到: {os.path.join(result_dir, 'metrics_comparison.xlsx')}")

    # 6. 动态绘图对比
    plt.figure(figsize=(12, 6), dpi=100)
    plt.plot(inv_real[-150:], label='Real SOH', color='black', alpha=0.6, linewidth=2)

    for name, pred in predictions.items():
        exp_cfg = next(e for e in cfg['ablation_experiments'] if name.startswith(e['name']))

        mae = results[name]['MAE']
        plt.plot(pred[-150:], label=f'{name} (MAE:{mae:.4f})',
                 color=exp_cfg['color'], linestyle=exp_cfg['linestyle'], linewidth=2)

    plt.title('Ablation Study: Method Comparison', fontsize=14)
    plt.ylabel('Capacity (Ah)', fontsize=12)
    plt.xlabel('Cycles', fontsize=12)
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    plt.savefig(os.path.join(result_dir, 'comparison_plot.png'), dpi=300, bbox_inches='tight')
    print(f"📈 图片已保存到: {os.path.join(result_dir, 'comparison_plot.png')}")
    plt.show()


if __name__ == "__main__":
    main()
