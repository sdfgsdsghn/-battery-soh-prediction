cfg = {
    "train_data_path": "data/processed/train_all.csv",
    "result_dir": "result",

    'dataset_name': 'NASA',
    'data_folder': 'data/processed',

    'dataset_map': {
        'NASA': 'train_all_16feat.csv',
        'HUST': 'hust_12batteries.csv',
        'MIT': 'mit_12feat.csv',
        'XJTU': 'xjtu_5batteries.csv',
        'CALCE': 'calce_12feat.csv'
    },


    'input_size': 14,  # CALCE 是 14 列（含 cycle + battery_id），实际特征 12 维
    'window_size': 10,
    'batch_size': 32,
    'hidden_size': 128,

    "alpha": 0.05,
    "epsilon": 0.05,
    "recovery_threshold": 0.05,

    "lr": 5e-4,
    "epochs": 300,
    "patience": 15,

    "ablation_experiments": [
        {
            "name": "CNN-LSTM-Attention",
            "alpha": 0.05,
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
