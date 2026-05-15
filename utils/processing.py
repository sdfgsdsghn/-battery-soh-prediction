import numpy as np
import pywt


def clean_with_3sigma(data):
    """
    3σ 过滤：剔除容量中的异常跳动点
    【关键修复】使用中位数代替均值，对异常值更鲁棒
    """
    median_val = np.median(data)  # 【修改】使用np.median代替np.mean
    std_val = np.std(data)
    cleaned = data.copy()

    mask = (data < median_val - 3 * std_val) | (data > median_val + 3 * std_val)
    cleaned[mask] = median_val

    return cleaned


def get_wavelet_trend(data):
    """
    小波分解：提取电池容量的"大趋势"（低频部分）
    原理：用小波把信号拆成趋势（低频）和波动（高频），只保留趋势
    """
    # 【修复】统一使用 symmetric mode，避免边界效应
    coeffs = pywt.wavedec(data, 'db4', mode='symmetric', level=1)
    trend_coeffs = [coeffs[0]] + [np.zeros_like(c) for c in coeffs[1:]]
    trend = pywt.waverec(trend_coeffs, 'db4', mode='symmetric')
    # 截断至原始长度
    return trend[:len(data)]
