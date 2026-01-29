"""
增量特征计算系统（高效版）
核心：每级别维护EMA状态 + 增量计算，单次更新O(1)
"""
import numpy as np
import pandas as pd
from typing import Dict, List, Optional
from datetime import timedelta


# ==================== 配置 ====================
TIMEFRAMES = {
    '1min': 1, '15min': 15, '30min': 30, '1h': 60,
    '2h': 120, '4h': 240, '12h': 720, '1d': 1440, '3d': 4320, '1w': 10080
}

FEATURE_NAMES = [
    # 形态特征（相对化，尺度无关）
    'price_slope_pct',      # 价格斜率（%变化/K线）
    'price_accel_pct',      # 价格加速度（斜率的变化）
    'price_angle',          # 价格倾斜角度（度）
    'DIF_slope_pct',        # DIF斜率（相对价格%）
    'DIF_accel_pct',        # DIF加速度
    'DIF_angle',            # DIF角度
    'DEA_slope_pct',        # DEA斜率（相对价格%）
    'DEA_accel_pct',        # DEA加速度
    'DEA_angle',            # DEA角度
    'angle_diff',           # DIF-DEA角度差
    'angle_diff_slope',     # 角度差变化率
    'angle_diff_accel',     # 角度差加速度
    'DIF_DEA_dist_pct',     # DIF-DEA距离（相对价格%）
    # 结构特征
    'cross_dist_pct',       # 到交叉点的距离（%）
    'price_to_MA5_pct',     # 价格相对MA5（%）
    'price_to_MA10_pct',    # 价格相对MA10（%）
    'cross_price_ratio',    # 交叉价格/当前价格比
]

# EMA参数
EMA_FAST = 3
EMA_SLOW = 18
EMA_SIGNAL = 6
ALPHA_FAST = 2.0 / (EMA_FAST + 1)
ALPHA_SLOW = 2.0 / (EMA_SLOW + 1)
ALPHA_SIGNAL = 2.0 / (EMA_SIGNAL + 1)


# ==================== 单级别增量计算器 ====================

class LevelCalculator:
    """
    单级别增量特征计算器
    
    维护状态：
    - EMA3, EMA18, DEA 的增量状态
    - MA5, MA10 的滑动窗口
    - 前值用于slope计算
    """
    
    def __init__(self, tf_name: str, max_bars: int = 10000):
        self.tf_name = tf_name
        self.minutes = TIMEFRAMES[tf_name]
        self.max_bars = max_bars
        
        # K线数据
        self._closes = np.zeros(max_bars, dtype=np.float64)
        self._count = 0
        self._current_bar = None  # [ts_val, o, h, l, c, v]
        
        # EMA状态（已完成K线的累积状态）
        self._ema_fast = 0.0
        self._ema_slow = 0.0
        self._dea = 0.0
        
        # MA滑动窗口（存储最近的close）
        self._ma5_window = np.zeros(5)
        self._ma10_window = np.zeros(10)
        self._ma5_idx = 0
        self._ma10_idx = 0
        
        # 用于slope/二阶导数的历史值 (最近5个完成K线的值)
        self._hist_close = np.zeros(5)
        self._hist_dif = np.zeros(5)
        self._hist_dea = np.zeros(5)
        self._hist_angle_diff = np.zeros(5)
        self._hist_idx = 0
        
        # 最新特征
        self.latest_features = np.full(17, np.nan)
    
    def update(self, timestamp: pd.Timestamp, o: float, h: float, l: float, c: float, v: float) -> bool:
        """
        更新K线，返回是否有K线收线
        """
        bar_start = self._get_bar_start(timestamp)
        bar_start_val = bar_start.value
        bar_completed = False
        
        if self._current_bar is None:
            self._current_bar = np.array([bar_start_val, o, h, l, c, v], dtype=np.float64)
        elif self._current_bar[0] != bar_start_val:
            # K线收线，更新状态
            self._on_bar_complete(self._current_bar[4])  # close
            bar_completed = True
            self._current_bar = np.array([bar_start_val, o, h, l, c, v], dtype=np.float64)
        else:
            # 更新当前K线
            self._current_bar[2] = max(self._current_bar[2], h)
            self._current_bar[3] = min(self._current_bar[3], l)
            self._current_bar[4] = c
            self._current_bar[5] += v
        
        # 计算当前特征
        self._compute_current_features()
        return bar_completed
    
    def _on_bar_complete(self, close: float):
        """K线收线时更新状态"""
        # 保存close
        if self._count < self.max_bars:
            self._closes[self._count] = close
            self._count += 1
        
        # 更新EMA状态
        if self._count == 1:
            self._ema_fast = close
            self._ema_slow = close
            self._dea = 0.0
        else:
            self._ema_fast = ALPHA_FAST * close + (1 - ALPHA_FAST) * self._ema_fast
            self._ema_slow = ALPHA_SLOW * close + (1 - ALPHA_SLOW) * self._ema_slow
        
        dif = self._ema_fast - self._ema_slow
        if self._count == 1:
            self._dea = dif
        else:
            self._dea = ALPHA_SIGNAL * dif + (1 - ALPHA_SIGNAL) * self._dea
        
        # 更新MA窗口
        self._ma5_window[self._ma5_idx % 5] = close
        self._ma5_idx += 1
        self._ma10_window[self._ma10_idx % 10] = close
        self._ma10_idx += 1
        
        # 更新历史值（用于slope）
        idx = self._hist_idx % 5
        self._hist_close[idx] = close
        self._hist_dif[idx] = dif
        self._hist_dea[idx] = self._dea
        
        # 计算并保存angle_diff（相对化斜率）
        if self._count >= 3:
            prev_idx = (idx - 2) % 5
            prev_close = self._hist_close[prev_idx]
            if prev_close > 0:
                dif_slope_pct = (dif - self._hist_dif[prev_idx]) / close * 100 / 2
                dea_slope_pct = (self._dea - self._hist_dea[prev_idx]) / close * 100 / 2
                dif_angle = np.degrees(np.arctan(dif_slope_pct))
                dea_angle = np.degrees(np.arctan(dea_slope_pct))
                self._hist_angle_diff[idx] = dif_angle - dea_angle
        
        self._hist_idx += 1
    
    def _calc_slope(self, hist: np.ndarray, current_idx: int) -> float:
        """从循环数组计算slope (window=2)"""
        prev_idx = (current_idx - 2) % 5
        return (hist[current_idx] - hist[prev_idx]) / 2
    
    def _compute_current_features(self):
        """计算当前特征（用已完成状态 + 当前K线）"""
        if self._current_bar is None or self._count < 3:
            return
        
        current_close = self._current_bar[4]
        
        # 临时EMA（不更新状态）
        curr_ema_fast = ALPHA_FAST * current_close + (1 - ALPHA_FAST) * self._ema_fast
        curr_ema_slow = ALPHA_SLOW * current_close + (1 - ALPHA_SLOW) * self._ema_slow
        curr_dif = curr_ema_fast - curr_ema_slow
        curr_dea = ALPHA_SIGNAL * curr_dif + (1 - ALPHA_SIGNAL) * self._dea
        
        # 临时MA
        if self._count >= 5:
            ma5 = (np.sum(self._ma5_window) - self._ma5_window[(self._ma5_idx - 1) % 5] + current_close) / 5
        else:
            ma5 = np.nan
        
        if self._count >= 10:
            ma10 = (np.sum(self._ma10_window) - self._ma10_window[(self._ma10_idx - 1) % 10] + current_close) / 10
        else:
            ma10 = np.nan
        
        # Slopes (用最近完成K线 + 当前)
        idx = (self._hist_idx - 1) % 5  # 最后一个完成K线的索引
        prev_idx = (idx - 1) % 5         # 前一个完成K线
        
        # 最近3个点: prev_close, last_close, current_close
        last_close = self._hist_close[idx]
        prev_close = self._hist_close[prev_idx]
        
        last_dif = self._hist_dif[idx]
        prev_dif = self._hist_dif[prev_idx]
        
        last_dea = self._hist_dea[idx]
        prev_dea = self._hist_dea[prev_idx]
        
        # ========== 相对化斜率（尺度无关）==========
        # 使用百分比变化率，使不同级别可比
        
        # 价格斜率：百分比变化/K线周期
        price_slope_pct = (current_close - prev_close) / prev_close * 100 / 2  # %/bar
        prev_price_slope_pct = (last_close - self._hist_close[(prev_idx - 1) % 5]) / self._hist_close[(prev_idx - 1) % 5] * 100 / 2
        price_accel_pct = price_slope_pct - prev_price_slope_pct
        
        # DIF/DEA斜率：相对于价格的变化
        dif_slope_pct = (curr_dif - prev_dif) / current_close * 100 / 2
        prev_dif_slope_pct = (last_dif - self._hist_dif[(prev_idx - 1) % 5]) / last_close * 100 / 2
        dif_accel_pct = dif_slope_pct - prev_dif_slope_pct
        
        dea_slope_pct = (curr_dea - prev_dea) / current_close * 100 / 2
        prev_dea_slope_pct = (last_dea - self._hist_dea[(prev_idx - 1) % 5]) / last_close * 100 / 2
        dea_accel_pct = dea_slope_pct - prev_dea_slope_pct
        
        # 角度（基于相对斜率计算）
        price_angle = np.degrees(np.arctan(price_slope_pct))
        dif_angle = np.degrees(np.arctan(dif_slope_pct))
        dea_angle = np.degrees(np.arctan(dea_slope_pct))
        
        # 角度差
        angle_diff = dif_angle - dea_angle
        
        # 角度差的变化
        last_angle_diff = self._hist_angle_diff[idx]
        prev_angle_diff = self._hist_angle_diff[prev_idx]
        angle_diff_slope = (angle_diff - prev_angle_diff) / 2
        
        prev_angle_diff_slope = (last_angle_diff - self._hist_angle_diff[(prev_idx - 1) % 5]) / 2
        angle_diff_accel = (angle_diff_slope - prev_angle_diff_slope) / 2
        
        # DIF-DEA距离（相对于价格）
        dif_dea_dist_pct = abs(curr_dif - curr_dea) / current_close * 100
        
        # ========== 结构特征 ==========
        # 预期交叉距离
        cross_dist_pct = 0.0
        cross_price_ratio = 1.0
        
        rel_slope = dif_slope_pct - dea_slope_pct
        if abs(rel_slope) > 1e-10:
            # 预计多少根K线后交叉
            bars_to_cross = (dea_angle - dif_angle) / rel_slope if rel_slope != 0 else np.nan
            if bars_to_cross > 0:
                # 交叉时的DIF值（相对当前价格）
                cross_dif_pct = curr_dif / current_close * 100 + dif_slope_pct * bars_to_cross
                cross_dist_pct = bars_to_cross  # 用K线数表示距离
                cross_price_ratio = 1 + cross_dif_pct / 100
        
        # 相对位置（已经是%）
        price_to_ma5_pct = (current_close - ma5) / ma5 * 100 if not np.isnan(ma5) and ma5 != 0 else 0
        price_to_ma10_pct = (current_close - ma10) / ma10 * 100 if not np.isnan(ma10) and ma10 != 0 else 0
        
        self.latest_features = np.array([
            price_slope_pct, price_accel_pct, price_angle,
            dif_slope_pct, dif_accel_pct, dif_angle,
            dea_slope_pct, dea_accel_pct, dea_angle,
            angle_diff, angle_diff_slope, angle_diff_accel,
            dif_dea_dist_pct,
            cross_dist_pct, price_to_ma5_pct, price_to_ma10_pct, cross_price_ratio
        ])
    
    def _get_bar_start(self, ts: pd.Timestamp) -> pd.Timestamp:
        m = self.minutes
        if m < 1440:
            total = ts.hour * 60 + ts.minute
            aligned = (total // m) * m
            return ts.replace(hour=aligned // 60, minute=aligned % 60, second=0, microsecond=0)
        elif m == 1440:
            return ts.replace(hour=0, minute=0, second=0, microsecond=0)
        elif m == 4320:
            base = pd.Timestamp('2025-01-01')
            days = (ts.date() - base.date()).days
            aligned = (days // 3) * 3
            return pd.Timestamp(base + timedelta(days=aligned))
        elif m == 10080:
            return pd.Timestamp(ts.date() - timedelta(days=ts.weekday()))
        return ts
    
    @property
    def current_close(self) -> float:
        return self._current_bar[4] if self._current_bar is not None else np.nan
    
    @property
    def count(self) -> int:
        return self._count


# ==================== 全级别系统 ====================

class RealTimeFeatureSystem:
    """全级别实时特征系统"""
    
    def __init__(self, timeframes: List[str] = None, max_bars: int = 10000):
        if timeframes is None:
            # 9个级别（不含1min基准）
            timeframes = ['15min', '30min', '1h', '2h', '4h', '12h', '1d', '3d', '1w']
        
        self.timeframes = sorted(
            [tf for tf in timeframes if tf in TIMEFRAMES],
            key=lambda x: TIMEFRAMES[x]
        )
        
        self.levels = {tf: LevelCalculator(tf, max_bars) for tf in self.timeframes}
        self.last_update: Optional[pd.Timestamp] = None
        self.n_features = len(FEATURE_NAMES)
    
    def update(self, timestamp: pd.Timestamp, o: float, h: float, l: float, c: float, v: float):
        """每分钟更新，O(级别数) 复杂度"""
        for tf in self.timeframes:
            self.levels[tf].update(timestamp, o, h, l, c, v)
        self.last_update = timestamp
    
    def get_all_features(self) -> Dict[str, np.ndarray]:
        return {tf: self.levels[tf].latest_features.copy() for tf in self.timeframes}
    
    def get_cross_level_features(self) -> np.ndarray:
        """全级别联动特征向量 [OHLCV(5) + 每级别17个特征]"""
        base = self.levels[self.timeframes[0]]
        if base._current_bar is None:
            return np.array([])
        
        bar = base._current_bar
        result = [bar[1], bar[2], bar[3], bar[4], bar[5]]  # OHLCV
        
        for tf in self.timeframes:
            result.extend(self.levels[tf].latest_features)
        
        return np.array(result)
    
    def get_cross_level_dict(self) -> Dict[str, float]:
        features = self.get_cross_level_features()
        if len(features) == 0:
            return {}
        
        columns = ['open', 'high', 'low', 'close', 'volume']
        for tf in self.timeframes:
            columns.extend([f'{tf}_{f}' for f in FEATURE_NAMES])
        
        return dict(zip(columns, features))
    
    def load_from_csv(self, filepath: str, show_progress: bool = True):
        """批量加载CSV"""
        df = pd.read_csv(filepath)
        df['timestamp'] = pd.to_datetime(df['open_time'], unit='ms')
        df = df.sort_values('timestamp').reset_index(drop=True)
        
        n = len(df)
        if show_progress:
            print(f"加载 {n} 条数据...")
        
        # 提取数组（避免逐行访问DataFrame）
        timestamps = df['timestamp'].values
        opens = df['open'].values
        highs = df['high'].values
        lows = df['low'].values
        closes = df['close'].values
        volumes = df['volume'].values
        
        for i in range(n):
            self.update(
                pd.Timestamp(timestamps[i]),
                opens[i], highs[i], lows[i], closes[i], volumes[i]
            )
            
            if show_progress and (i + 1) % 10000 == 0:
                print(f"  {i+1}/{n} ({100*(i+1)/n:.1f}%)")
        
        if show_progress:
            print("完成")
    
    def get_summary(self) -> Dict:
        return {
            'timeframes': self.timeframes,
            'last_update': self.last_update,
            'completed_bars': {tf: self.levels[tf].count for tf in self.timeframes},
            'n_features_per_level': self.n_features,
            'total_features': 5 + self.n_features * len(self.timeframes)
        }


def create_system(timeframes: List[str] = None) -> RealTimeFeatureSystem:
    return RealTimeFeatureSystem(timeframes=timeframes)
