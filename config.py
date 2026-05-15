cfg = {
    "train_data_path": "data/processed/train_all.csv",
    "result_dir": "result",

    'dataset_name': 'CALCE',
    'data_folder': 'data/processed',

    'dataset_map': {
        'CALCE': 'calce_16feat.csv'
    },


    'input_size': 16,  # CALCE 16维特征（去掉cycle/battery_id/capacity/SOH后）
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
