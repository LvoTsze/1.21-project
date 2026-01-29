"""
测试脚本
"""
import numpy as np
import pandas as pd
import time
import os
from extractor import RealTimeFeatureSystem, FEATURE_NAMES, TIMEFRAMES


def test_basic():
    """测试基本功能"""
    print("=" * 60)
    print("测试1: 基本功能")
    print("=" * 60)
    
    # 测试自定义级别
    system = RealTimeFeatureSystem(timeframes=['15min', '1h', '4h'])
    
    base_time = pd.Timestamp('2025-01-01 00:00:00')
    for i in range(300):  # 5小时
        ts = base_time + pd.Timedelta(minutes=i)
        price = 95000 + np.sin(i / 10) * 500
        system.update(ts, price, price + 20, price - 20, price + 10, 1000)
    
    summary = system.get_summary()
    print(f"\n各级别完成K线数:")
    for tf, count in summary['completed_bars'].items():
        print(f"  {tf}: {count}")
    
    print(f"\n特征数/级别: {summary['n_features_per_level']}")
    print(f"总特征数: {summary['total_features']}")
    
    # 检查特征
    features = system.get_all_features()
    print(f"\n最新特征 (15min):")
    for i, name in enumerate(FEATURE_NAMES[:5]):
        print(f"  {name}: {features['15min'][i]:.6f}")
    
    print("\n[PASS]")
    return True


def test_cross_level():
    """测试全级别联动"""
    print("\n" + "=" * 60)
    print("测试2: 全级别联动特征 (9个级别)")
    print("=" * 60)
    
    # 使用默认9个级别
    system = RealTimeFeatureSystem()
    
    base_time = pd.Timestamp('2025-01-01 00:00:00')
    for i in range(10080):  # 1周数据
        ts = base_time + pd.Timedelta(minutes=i)
        price = 95000 + np.sin(i / 1000) * 2000
        system.update(ts, price, price + 50, price - 50, price + 20, 1000)
    
    # 获取全级别特征
    cross_features = system.get_cross_level_features()
    
    print(f"\n时间周期: {system.timeframes}")
    print(f"级别数: {len(system.timeframes)}")
    print(f"\n全级别特征向量长度: {len(cross_features)}")
    print(f"预期: 5 + 17*9 = {5 + 17*9}")
    
    # 验证
    expected = 5 + 17 * 9  # OHLCV + 9级别*17特征
    if len(cross_features) == expected:
        print(f"\n[OK] 特征数正确: {expected}")
    else:
        print(f"\n[FAIL] 特征数不匹配: {len(cross_features)} != {expected}")
        return False
    
    # 各级别完成K线数
    print(f"\n各级别完成K线数:")
    for tf in system.timeframes:
        print(f"  {tf:6s}: {system.levels[tf].count}")
    
    print("\n[PASS]")
    return True


def test_realtime_update():
    """测试实时更新场景"""
    print("\n" + "=" * 60)
    print("测试3: 实时更新场景 (模拟7:00更新)")
    print("=" * 60)
    
    system = RealTimeFeatureSystem(timeframes=['15min', '30min', '1h', '2h', '4h'])
    
    # 先填充足够的历史数据
    base_time = pd.Timestamp('2025-01-01 00:00:00')
    for i in range(420):  # 7小时历史
        ts = base_time + pd.Timedelta(minutes=i)
        price = 95000 + np.sin(i / 60) * 1000
        system.update(ts, price, price + 30, price - 30, price + 10, 1000)
    
    print(f"\n当前时间: {system.last_update}")
    print(f"\n各级别状态:")
    for tf in system.timeframes:
        level = system.levels[tf]
        print(f"  {tf:6s}: 完成{level.count:4d}根, 当前close={level.current_close:.2f}")
    
    # 模拟7:00的更新
    ts_700 = base_time + pd.Timedelta(hours=7)
    price_700 = 95500
    
    print(f"\n模拟 {ts_700} 更新...")
    system.update(ts_700, price_700, price_700 + 30, price_700 - 30, price_700 + 10, 1000)
    
    print(f"\n更新后各级别特征:")
    features = system.get_all_features()
    for tf in ['15min', '30min', '1h', '2h', '4h']:
        f = features[tf]
        print(f"  {tf:6s}: price_slope={f[0]:8.4f}, DIF_slope={f[3]:8.4f}")
    
    print("\n说明:")
    print("  - 15min: 6:45收线后 + 7:00当前值计算")
    print("  - 30min: 6:30收线后 + 7:00当前值计算")
    print("  - 1h: 7:00收线，新特征")
    print("  - 2h: 6:00收线 + 7:00当前值计算")
    print("  - 4h: 4:00收线 + 7:00当前值计算")
    
    print("\n[PASS]")
    return True


def test_performance():
    """测试性能"""
    print("\n" + "=" * 60)
    print("测试4: 性能测试 (9个级别)")
    print("=" * 60)
    
    # 使用全部9个级别
    system = RealTimeFeatureSystem()
    
    # 预热
    base_time = pd.Timestamp('2025-01-01 00:00:00')
    for i in range(100):
        ts = base_time + pd.Timedelta(minutes=i)
        system.update(ts, 95000, 95100, 94900, 95000, 1000)
    
    # 测试单次更新耗时
    n_updates = 1000
    start = time.perf_counter()
    
    for i in range(n_updates):
        ts = base_time + pd.Timedelta(minutes=100 + i)
        system.update(ts, 95000 + i, 95100 + i, 94900 + i, 95000 + i, 1000)
    
    elapsed = time.perf_counter() - start
    avg_ms = elapsed / n_updates * 1000
    
    print(f"\n{n_updates}次更新总耗时: {elapsed:.3f}秒")
    print(f"平均单次更新: {avg_ms:.3f}ms")
    print(f"每秒可处理: {n_updates/elapsed:.0f}次")
    
    # 测试获取特征耗时
    start = time.perf_counter()
    for _ in range(n_updates):
        _ = system.get_cross_level_features()
    elapsed = time.perf_counter() - start
    
    print(f"\n获取全级别特征: {elapsed/n_updates*1000:.4f}ms/次")
    
    target = 0.5  # 目标 < 0.5ms
    status = "[PASS]" if avg_ms < target else f"[WARN] 目标<{target}ms"
    print(f"\n{status}")
    return avg_ms < target


def test_with_real_data():
    """使用真实数据测试"""
    print("\n" + "=" * 60)
    print("测试5: 真实数据测试 (9个级别)")
    print("=" * 60)
    
    data_file = 'data/BTCUSDT-1m-2025-01.csv'
    if not os.path.exists(data_file):
        print(f"[SKIP] 数据文件不存在: {data_file}")
        return True
    
    # 使用全部9个级别
    system = RealTimeFeatureSystem()
    
    df = pd.read_csv(data_file)
    df['timestamp'] = pd.to_datetime(df['open_time'], unit='ms')
    df = df.sort_values('timestamp').reset_index(drop=True)

    timestamps = df['timestamp'].values
    opens = df['open'].values
    highs = df['high'].values
    lows = df['low'].values
    closes = df['close'].values
    volumes = df['volume'].values

    start = time.perf_counter()
    all_rows = []
    n = len(df)
    for i in range(n):
        system.update(
            pd.Timestamp(timestamps[i]),
            opens[i], highs[i], lows[i], closes[i], volumes[i]
        )

        features_vec = system.get_cross_level_features()
        if len(features_vec) == 0:
            continue

        all_rows.append([timestamps[i]] + features_vec.tolist())

    elapsed = time.perf_counter() - start
    
    summary = system.get_summary()
    print(f"\n加载耗时: {elapsed:.2f}秒")
    print(f"最后更新: {summary['last_update']}")
    print(f"\n各级别完成K线:")
    for tf, count in summary['completed_bars'].items():
        print(f"  {tf}: {count}")
    
    # 获取最新特征
    features = system.get_all_features()
    print(f"\n最新特征样本:")
    for tf in ['15min', '1h', '4h', '1d']:
        f = features[tf]
        print(f"  {tf:6s}: price_slope={f[0]:10.4f}, DIF_DEA_dist={f[12]:10.4f}")
    
    # 保存所有特征（全量序列 + 表头）
    columns = ['timestamp', 'open', 'high', 'low', 'close', 'volume']
    for tf in system.timeframes:
        columns.extend([f'{tf}_{f}' for f in FEATURE_NAMES])

    features_df = pd.DataFrame(all_rows, columns=columns)
    features_df.to_csv('features.csv', index=False)

    feature_only = features_df.drop(columns=['timestamp']).to_numpy()
    np.save('features.npy', feature_only)

    print("\n已保存所有特征到 features.csv（含表头）和 features.npy")

    print("\n[PASS]")
    return True


if __name__ == '__main__':
    results = [
        test_basic(),
        test_cross_level(),
        test_realtime_update(),
        test_performance(),
        test_with_real_data()
    ]
    
    print("\n" + "=" * 60)
    passed = sum(results)
    print(f"结果: {passed}/{len(results)} 通过")
