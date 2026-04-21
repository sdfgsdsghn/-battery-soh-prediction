import numpy as np
import pywt

def clean_with_3sigma(data):
    """
    3σ 过滤：剔除容量中的异常跳动点
    原理：超过均值±3倍标准差的数据，替换为均值
    """
    mean_val = np.mean(data)
    std_val = np.std(data)
    cleaned = data.copy()
    # 找出异常点并替换
    mask = (data < mean_val - 3 * std_val) | (data > mean_val + 3 * std_val)
    cleaned[mask] = mean_val
    return cleaned

def get_wavelet_trend(data):
    """
    小波分解：提取电池容量的"大趋势"（低频部分）
    原理：用小波把信号拆成趋势（低频）和波动（高频），只保留趋势
    """
    # 【修改】将 mode='per' 改为 mode='symmetric'，避免尾部虚假反弹
    coeffs = pywt.wavedec(data, 'db4', mode='symmetric', level=1)
    trend_coeffs = [coeffs[0]] + [None] * (len(coeffs) - 1)
    trend = pywt.waverec(trend_coeffs, 'db4', mode='per')
    # 截断至原始长度
    return trend[:len(data)]
