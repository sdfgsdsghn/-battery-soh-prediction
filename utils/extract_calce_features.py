import pandas as pd
import numpy as np
import os
import glob
import re
from scipy.stats import skew, kurtosis
from scipy import signal


def _parse_date_key(filename):
    """Parse month/day from CS2_XX_M_D_YY.xlsx filename for chronological sort."""
    base = os.path.basename(filename)
    m = re.match(r'CS2_\d+_(\d+)_(\d+)_(\d+)\.xlsx', base)
    if m:
        month, day, year = int(m.group(1)), int(m.group(2)), int(m.group(3))
        return (year, month, day)
    return (0, 0, 0)


def _calc_entropy(sig):
    if len(sig) < 2:
        return 0.0
    f, Pxx = signal.welch(sig, fs=1.0, nperseg=min(32, len(sig)))
    Pxx_norm = Pxx / (Pxx.sum() + 1e-10)
    return float(-np.sum(Pxx_norm * np.log2(Pxx_norm + 1e-10)))


def _find_channel_sheet(xl_file):
    """Return the first sheet whose name starts with 'Channel'."""
    xl = pd.ExcelFile(xl_file)
    for name in xl.sheet_names:
        if name.lower().startswith('channel'):
            return name
    return None


def extract_calce_features(battery_dir, battery_id):
    """
    Extract 16 features per charge cycle from one CALCE battery subfolder.

    Steps in CALCE CS2 data:
        1 = rest before charge
        2 = CC charge (constant current ~0.55A)
        4 = CV charge (constant voltage ~4.2V, tapering current)
        7 = discharge (current ~-1.1A)

    NOTE: Charge_Capacity and Discharge_Capacity are cumulative within each
    file (not reset per cycle). Per-cycle capacity = max - min within the step.
    """
    xlsx_files = sorted(glob.glob(os.path.join(battery_dir, '*.xlsx')),
                        key=_parse_date_key)
    if not xlsx_files:
        print(f"  No Excel files found in {battery_dir}")
        return None

    print(f"  Found {len(xlsx_files)} files for {battery_id}")

    all_frames = []
    global_cycle = 0

    for f in xlsx_files:
        sheet = _find_channel_sheet(f)
        if sheet is None:
            print(f"  Skip {os.path.basename(f)}: no Channel sheet")
            continue
        try:
            df = pd.read_excel(f, sheet_name=sheet)
        except Exception as e:
            print(f"  Skip {os.path.basename(f)}: {e}")
            continue

        max_local = df['Cycle_Index'].max()
        df['_global_cycle'] = df['Cycle_Index'] + global_cycle
        global_cycle += max_local
        all_frames.append(df)

    if not all_frames:
        return None

    full = pd.concat(all_frames, ignore_index=True)
    print(f"  Total rows: {len(full)}, global cycles: {global_cycle}")

    records = []
    for cyc_idx, cyc_df in full.groupby('_global_cycle'):
        cc = cyc_df[cyc_df['Step_Index'] == 2]   # CC charge
        cv = cyc_df[cyc_df['Step_Index'] == 4]   # CV charge
        dis = cyc_df[cyc_df['Step_Index'] == 7]  # discharge

        if len(cc) < 5 or len(dis) < 5:
            continue

        v = cc['Voltage(V)'].values
        i = cc['Current(A)'].values
        t_cc = cc['Step_Time(s)'].values

        # Discharge_Capacity is cumulative within the file; per-cycle = max - min
        discharge_cap = dis['Discharge_Capacity(Ah)'].max() - dis['Discharge_Capacity(Ah)'].min()
        if discharge_cap <= 0 or np.isnan(discharge_cap):
            continue

        row = {'cycle': int(cyc_idx), 'battery_id': battery_id}

        # --- voltage stats (CC charge) ---
        row['v_mean'] = float(np.mean(v))
        row['v_std'] = float(np.std(v))
        row['v_skew'] = float(skew(v))
        row['v_kurt'] = float(kurtosis(v))

        # --- current stats (CC charge) ---
        row['i_mean'] = float(np.mean(i))
        row['i_std'] = float(np.std(i))
        row['i_skew'] = float(skew(i))
        row['i_kurt'] = float(kurtosis(i))

        # --- slope features (first half of CC charge) ---
        half = max(len(v) // 2, 2)
        if half >= 2 and len(t_cc) >= half:
            row['v_slope'] = float(np.polyfit(t_cc[:half], v[:half], 1)[0])
            row['i_slope'] = float(np.polyfit(t_cc[:half], i[:half], 1)[0])
        else:
            row['v_slope'] = 0.0
            row['i_slope'] = 0.0

        # --- entropy features ---
        row['v_entropy'] = _calc_entropy(v)
        row['i_entropy'] = _calc_entropy(i)

        # --- aggregate charge features (CC + CV) ---
        # Charge_Capacity/Energy are also cumulative; per-cycle = max - min
        cc_cv = pd.concat([cc, cv])
        charge_time = float(t_cc[-1] - t_cc[0]) if len(t_cc) > 1 else 0.0
        row['charge_time'] = charge_time
        row['charge_capacity'] = float(
            cc_cv['Charge_Capacity(Ah)'].max() - cc_cv['Charge_Capacity(Ah)'].min())
        row['charge_energy'] = float(
            cc_cv['Charge_Energy(Wh)'].max() - cc_cv['Charge_Energy(Wh)'].min())

        # --- internal resistance (mean over CC) ---
        ir = cc['Internal_Resistance(Ohm)'].replace(0, np.nan).dropna()
        row['internal_resistance'] = float(ir.mean()) if len(ir) > 0 else 0.0

        # --- target ---
        row['capacity'] = float(discharge_cap)

        records.append(row)

    if not records:
        print(f"  No valid cycles extracted for {battery_id}")
        return None

    df_out = pd.DataFrame(records)
    df_out['SOH'] = df_out['capacity'] / df_out['capacity'].iloc[0]

    print(f"  Extracted {len(df_out)} cycles | "
          f"capacity: {df_out['capacity'].min():.4f}~{df_out['capacity'].max():.4f} Ah | "
          f"SOH: {df_out['SOH'].min():.4f}~{df_out['SOH'].max():.4f}")
    return df_out


def build_calce_dataset(raw_base_dir='data/raw/CALCE data',
                        save_dir='data/processed',
                        output_name='calce_16feat.csv'):
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)

    if not os.path.isabs(raw_base_dir):
        raw_base_dir = os.path.join(project_root, raw_base_dir)
    if not os.path.isabs(save_dir):
        save_dir = os.path.join(project_root, save_dir)
    os.makedirs(save_dir, exist_ok=True)

    battery_folders = sorted([
        d for d in os.listdir(raw_base_dir)
        if os.path.isdir(os.path.join(raw_base_dir, d))
    ])

    if not battery_folders:
        print(f"No battery subfolders found in {raw_base_dir}")
        return None

    print(f"Found batteries: {battery_folders}")
    all_dfs = []

    for bat_name in battery_folders:
        bat_dir = os.path.join(raw_base_dir, bat_name)
        print(f"\nProcessing {bat_name} ...")
        df = extract_calce_features(bat_dir, bat_name)
        if df is not None:
            all_dfs.append(df)

    if not all_dfs:
        print("No data extracted.")
        return None

    combined = pd.concat(all_dfs, ignore_index=True)
    out_path = os.path.join(save_dir, output_name)
    combined.to_csv(out_path, index=False)

    print(f"\n{'='*60}")
    print(f"Saved: {out_path}")
    print(f"Total rows: {len(combined)} | Batteries: {combined['battery_id'].nunique()}")
    print("Columns:")
    for i, c in enumerate(combined.columns):
        print(f"  [{i}] {c}")
    return combined


if __name__ == '__main__':
    build_calce_dataset()
