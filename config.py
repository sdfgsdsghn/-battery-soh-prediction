cfg = {
    # 1. 路径配置
    "train_data_path": "data/processed/train_all.csv",
    "result_dir": "result",

    # 数据集选择（改这里即可切换数据源）
    'dataset_name': 'NASA',  # 可选：NASA, HUST, MIT, XJTU
    # 路径配置（根据名称自动拼接）
    'data_folder': 'data/processed',

    # 数据集文件名映射
    'dataset_map': {
        'NASA': 'train_all_12feat.csv',
        'HUST': 'hust_12batteries.csv',
        'MIT': 'mit_12feat.csv',  # 预留未来扩展
        'XJTU': 'xjtu_5batteries.csv'  # 预留未来扩展
    },


    # --- 数据维度设置（必须有） ---
    'input_size': 12,  # <--- 确保这里是 12
    'window_size': 10,
    'batch_size': 32,

    # 3. 物理约束参数
    "alpha": 0.005,
    "epsilon": 0.05,

    # 4. 训练参数
    "lr": 1e-3,
    "epochs": 200,

    # 5. 消融实验配置
    "ablation_experiments": [
        {
            "name": "CNN-LSTM-Attention",
            "alpha": 0.0007,
            "color": "red",
            "linestyle": "-"
        },
        {
            "name": "Pure Data-driven",
            "alpha": 0.0,
            "color": "blue",
            "linestyle": "--"
        }
    ]
}
