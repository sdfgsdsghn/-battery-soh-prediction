import torch
import numpy as np
import os
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False
from models.dual_branch import OptimizedBatteryNet
from models.baselines import GRUModel, BiLSTMModel, TraditionalLSTMModel, SVRWrapper
from trainer import BatteryTrainer
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from config import cfg
import pandas as pd


def run_single_test(exp_cfg, X, y, last_caps, train_loader, input_size, train_size, trainer_obj):
    config = {
        'input_size': input_size,
        'hidden_size': cfg.get('hidden_size', 128),
        'alpha': exp_cfg['alpha'],
        'epsilon': cfg.get('epsilon', 0.05)
    }
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = OptimizedBatteryNet(config)
    use_physics = (exp_cfg['alpha'] > 0)
    trainer = BatteryTrainer(model, use_physics=use_physics, use_scheduler=True)
    trainer.scaler = trainer_obj.scaler
    trainer.cap_scaler = trainer_obj.cap_scaler  # ← 传递cap_scaler

    print(f"\n>>> 正在运行实验: {exp_cfg['name']}")
    trainer.train(train_loader, epochs=cfg['epochs'])

    model.eval()
    with torch.no_grad():
        test_input = X[train_size:].to(device)
        outputs = model(test_input)
        pred_gpu = outputs[0] if isinstance(outputs, tuple) else outputs
        pred_norm = pred_gpu.cpu().numpy()

        # ← 用cap_scaler直接还原，不需要dummy矩阵
        def denormalize(data_norm):
            return trainer.cap_scaler.inverse_transform(
                data_norm.reshape(-1, 1)
            ).flatten()

        return denormalize(pred_norm)


def run_baseline_model(model_name, model, X, y, train_loader, train_size, input_size, trainer_obj):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    trainer = BatteryTrainer(model, use_physics=False, use_scheduler=True)
    trainer.scaler = trainer_obj.scaler
    trainer.cap_scaler = trainer_obj.cap_scaler  # ← 传递cap_scaler

    print(f"\n>>> 正在运行基线模型: {model_name}")
    trainer.train(train_loader, epochs=cfg['epochs'])

    model.eval()
    with torch.no_grad():
        test_input = X[train_size:].to(device)
        pred_gpu = model(test_input)
        pred_norm = pred_gpu.cpu().numpy()

        # ← 用cap_scaler直接还原
        def denormalize(data_norm):
            return trainer.cap_scaler.inverse_transform(
                data_norm.reshape(-1, 1)
            ).flatten()




        return denormalize(pred_norm)


def calculate_metrics(real, pred):
    if np.any(np.isnan(real)) or np.any(np.isnan(pred)):
        print("⚠️ 警告：输入数据包含 NaN 值")
        mask = ~(np.isnan(real) | np.isnan(pred))
        real = real[mask]
        pred = pred[mask]

    mae = mean_absolute_error(real, pred)
    rmse = np.sqrt(mean_squared_error(real, pred))
    epsilon = 1e-8
    mape = np.mean(np.abs((real - pred) / (real + epsilon))) * 100
    r2 = r2_score(real, pred)
    return mae, rmse, mape, r2


def main():
    print("=" * 60)
    print(" 电池 SOH 预测系统 - 基线对比实验")
    print("=" * 60)

    input_size, window_size, batch_size = cfg['input_size'], cfg['window_size'], cfg['batch_size']
    project_root = os.path.dirname(os.path.abspath(__file__))

    dataset_name = cfg['dataset_name']
    filename = cfg['dataset_map'].get(dataset_name)

    if not filename:
        raise ValueError(f"不支持的数据集:{dataset_name}")

    data_path = os.path.join(project_root, cfg['data_folder'], filename)

    if not os.path.exists(data_path):
        raise FileNotFoundError(f"找不到文件:{data_path}")

    print(f"\n 正在加载数据集:【{dataset_name}】 -> {filename}")

    selected_batteries = ['CS2_35', 'CS2_36', 'CS2_37', 'CS2_38']

    data_preparer = BatteryTrainer(None)
    X, y, last_caps = data_preparer.prepare_data(
        data_path, window_size,
        split_ratio=(0.6, 0.2, 0.2),
        battery_ids=selected_batteries
    )

    # 数据质量检查
    print(f"\n🔍 数据质量检查:")
    print(f"   X中NaN数量: {torch.isnan(X).sum().item()}")
    print(f"   y中NaN数量: {torch.isnan(y).sum().item()}")

    nan_mask_x = torch.isnan(X).any(dim=(1, 2))
    nan_mask_y = torch.isnan(y).any(dim=1)
    nan_mask = nan_mask_x | nan_mask_y
    valid_mask = ~nan_mask

    if valid_mask.sum() < len(X):
        print(f"⚠️  检测到 {nan_mask.sum().item()} 个包含NaN的样本，正在清理...")
        X = X[valid_mask]
        y = y[valid_mask]
        last_caps = last_caps[valid_mask]
        print(f"✅ 清理完成，剩余样本数: {len(X)}")
    else:
        print("✅ 数据质量良好，无 NaN 值")

    train_size = int(len(X) * 0.6)
    val_size = int(len(X) * 0.2)

    print(f"✅ 数据加载完成")
    print(f"训练集: {train_size} | 验证集: {val_size} | 测试集: {len(X) - train_size - val_size}")

    train_ds = TensorDataset(X[:train_size], y[:train_size], last_caps[:train_size])
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=False)

    # ← 用cap_scaler直接还原真实容量，不需要dummy矩阵
    denormalized_real_capacity = data_preparer.cap_scaler.inverse_transform(
        y[train_size:].numpy()
    ).flatten()

    print(f"\n🔧 真实容量范围: [{denormalized_real_capacity.min():.4f}, {denormalized_real_capacity.max():.4f}] Ah")

    # 消融实验
    print(f"\n 开始消融实验...")
    results = {}
    predictions = {}

    for exp_cfg in cfg['ablation_experiments']:
        alpha_val = exp_cfg.get('alpha', 0.0)
        full_name = f"{exp_cfg['name']} (α={alpha_val})"

        print(f"   🔧 配置检查: alpha={alpha_val}, epsilon={cfg.get('epsilon', 0.05)}")

        print(f"\n>>> 正在运行实验: {full_name}")
        pred = run_single_test(exp_cfg, X, y, last_caps, train_loader, input_size, train_size, data_preparer)
        print(f"    预测范围: [{pred.min():.4f}, {pred.max():.4f}] Ah")

        mae, rmse, mape, r2 = calculate_metrics(denormalized_real_capacity, pred)
        results[full_name] = {"MAE": mae, "RMSE": rmse, "MAPE": mape, "R2": r2}
        predictions[full_name] = pred

        print(f"   ✅ {full_name} 完成 | MAE: {mae:.4f} | RMSE: {rmse:.4f} | MAPE: {mape:.2f}% | R²: {r2:.4f}")

    # 基线模型
    print(f"\n 开始基线模型对比实验...")

    baselines = {
        'SVR': SVRWrapper(input_size, window_size, C=1.0, kernel='rbf'),
        'GRU': GRUModel(input_size, hidden_size=128, num_layers=2, dropout=0.2),
        'Traditional_LSTM': TraditionalLSTMModel(input_size, hidden_size=128, num_layers=2, dropout=0.2),
        'BiLSTM': BiLSTMModel(input_size, hidden_size=128, num_layers=2, dropout=0.2)
    }

    for baseline_name, baseline_model in baselines.items():
        print(f"\n>>> 正在训练基线模型: {baseline_name}")

        if baseline_name == 'SVR':
            baseline_model.fit(X[:train_size], y[:train_size])
            pred_norm = baseline_model.predict(X[train_size:]).numpy().flatten()
            # SVR输出也是归一化的capacity，用cap_scaler还原
            pred = data_preparer.cap_scaler.inverse_transform(
                pred_norm.reshape(-1, 1)
            ).flatten()
        else:
            pred = run_baseline_model(
                baseline_name, baseline_model, X, y,
                train_loader, train_size, input_size, data_preparer
            )

        mae, rmse, mape, r2 = calculate_metrics(denormalized_real_capacity, pred)
        results[baseline_name] = {"MAE": mae, "RMSE": rmse, "MAPE": mape, "R2": r2}
        predictions[baseline_name] = pred

        print(f"   ✅ {baseline_name} 完成 | MAE: {mae:.4f} | RMSE: {rmse:.4f} | MAPE: {mape:.2f}% | R²: {r2:.4f}")

    # 打印汇总结果
    print("\n" + "=" * 100)
    print(" 所有实验完成！对比结果：")
    print("=" * 100)
    print(f"{'实验名称':<35} | {'MAE (Ah)':<10} | {'RMSE (Ah)':<10} | {'MAPE (%)':<10} | {'R²':<10}")
    print("-" * 100)
    for name, met in results.items():
        print(f"{name:<35} | {met['MAE']:<10.4f} | {met['RMSE']:<10.4f} | {met['MAPE']:<10.2f}% | {met['R2']:<10.4f}")
    print("=" * 100)

    # 保存结果
    result_dir = str(os.path.join(project_root, cfg.get('result_dir', 'result')))
    os.makedirs(result_dir, exist_ok=True)

    res_df = pd.DataFrame(results).T
    res_df.to_excel(os.path.join(result_dir, 'metrics_comparison.xlsx'))
    print(f"\n📊 结果已保存到: {os.path.join(result_dir, 'metrics_comparison.xlsx')}")

    # 画图
    plt.figure(figsize=(16, 8), dpi=100)
    plt.plot(denormalized_real_capacity, label='真实容量 (Real)', color='black', linewidth=2.5, alpha=0.8)

    model_styles = {
        'CNN-LSTM-Attention': {'color': 'red', 'linestyle': '-', 'width': 2},
        'Pure Data-driven': {'color': 'blue', 'linestyle': '--', 'width': 2},
        'SVR': {'color': 'green', 'linestyle': ':', 'width': 1.5},
        'GRU': {'color': 'orange', 'linestyle': '-.', 'width': 1.5},
        'Traditional_LSTM': {'color': 'purple', 'linestyle': '--', 'width': 1.5},
        'BiLSTM': {'color': 'brown', 'linestyle': ':', 'width': 1.5}
    }

    for name, pred in predictions.items():
        model_name = name.split(' (')[0] if ' (' in name else name
        if model_name in model_styles:
            style = model_styles[model_name]
            mae = results[name]['MAE']
            plt.plot(pred,
                     label=f'{model_name} (MAE: {mae:.4f})',
                     color=style['color'],
                     linestyle=style['linestyle'],
                     linewidth=style['width'],
                     alpha=0.8)

    plt.title('电池容量预测：不同模型性能对比', fontsize=16, fontweight='bold', pad=15)
    plt.ylabel('容量 (Ah)', fontsize=13, fontweight='bold')
    plt.xlabel('循环次数 (Cycles)', fontsize=13, fontweight='bold')
    plt.legend(fontsize=10, loc='best', framealpha=0.9, edgecolor='gray')
    plt.grid(True, alpha=0.3, linestyle='--')
    plt.tight_layout()

    performance_text = "性能排名 (MAE越小越好):\n"
    sorted_results = sorted(results.items(), key=lambda x: x[1]['MAE'])
    for i, (name, met) in enumerate(sorted_results, 1):
        performance_text += f"{i}. {name.split(' (')[0]}: {met['MAE']:.4f}\n"

    plt.figtext(0.02, 0.02, performance_text, fontsize=9,
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8),
                verticalalignment='bottom')

    plt.savefig(os.path.join(result_dir, 'comparison_plot.png'), dpi=300, bbox_inches='tight')
    print(f"📈 图片已保存到: {os.path.join(result_dir, 'comparison_plot.png')}")
    plt.show()


if __name__ == "__main__":
    torch.manual_seed(42)
    np.random.seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)
    main()
