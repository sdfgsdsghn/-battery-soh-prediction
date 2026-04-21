import pandas as pd
import glob
import os


def merge_csv_files(input_dir='data/processed', output_file='data/processed/train_all.csv'):
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    input_dir = os.path.join(project_root, input_dir)
    output_file = os.path.join(project_root, output_file)

    all_files = glob.glob(os.path.join(input_dir, "*_standard.csv"))

    print(f"📁 搜索目录: {input_dir}")
    print(f"🔍 找到的文件: {all_files}")

    li = []
    for filename in all_files:
        df = pd.read_csv(filename, index_col=None, header=0)
        df['battery_id'] = os.path.basename(filename).split('_')[0]
        li.append(df)

    frame = pd.concat(li, axis=0, ignore_index=True)
    frame.to_csv(output_file, index=False)
    print(f"✅ 所有数据集已合并！总样本数: {len(frame)}，已保存至: {output_file}")


if __name__ == "__main__":
    merge_csv_files()
