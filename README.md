# 多级别实时特征系统（高性能版）

全级别联动 + 每分钟实时更新 + Numba JIT优化

## 文件结构

```
features.py   - Numba JIT优化的特征计算核心
extractor.py  - 全级别实时特征系统
test.py       - 测试脚本
data/         - 数据文件
```

## 核心特性

1. **全级别联动**：小级别数据自动包含所有大级别特征
2. **增量更新**：每分钟只计算变化部分
3. **内存预分配**：避免频繁内存分配
4. **Numba JIT**：核心计算使用即时编译加速

## 特征列表（17个/级别）

### 形态特征 (13个)
- `price_slope`, `price_second_derivative`, `price_angle`
- `DIF_slope`, `DIF_second_derivative`, `DIF_angle`
- `DEA_slope`, `DEA_second_derivative`, `DEA_angle`
- `angle_diff`, `angle_diff_slope`, `angle_diff_second_derivative`
- `DIF_DEA_distance`

### 结构特征 (4个)
- `predicted_cross_price`, `price_to_MA5`, `price_to_MA10`, `price_to_cross`

## 快速使用

```python
from extractor import RealTimeFeatureSystem

# 创建系统（指定级别）
system = RealTimeFeatureSystem(
    timeframes=['1min', '15min', '1h', '4h'],
    max_bars=50000
)

# 加载历史数据
system.load_from_csv('data/BTCUSDT-1m-2025-01.csv')

# 获取全级别联动特征（DataFrame）
df = system.get_cross_level_df(last_n=1000)
# 列: open, high, low, close, volume, 
#     1min_price_slope, ..., 1min_xxx (17个)
#     15min_price_slope, ..., 15min_xxx (17个)
#     1h_price_slope, ..., 1h_xxx (17个)
#     4h_price_slope, ..., 4h_xxx (17个)

# 实时更新（每分钟调用）
system.update(timestamp, open, high, low, close, volume)

# 获取最新特征（用于实时预测）
latest = system.get_latest_features()  # Dict
```

## 性能指标

- 单次更新：<0.5ms
- 获取最新特征：<0.1ms  
- 每秒可处理：>2000次更新

## 全级别特征说明

以 `timeframes=['1min', '15min', '1h', '4h']` 为例：

| 列范围 | 内容 |
|--------|------|
| 0-4 | OHLCV |
| 5-21 | 1min特征 (17个) |
| 22-38 | 15min特征 (17个) |
| 39-55 | 1h特征 (17个) |
| 56-72 | 4h特征 (17个) |

大级别特征通过**前向填充**对齐到小级别时间戳。

## 依赖

```
numpy
pandas
numba
```

安装：`pip install numba`
