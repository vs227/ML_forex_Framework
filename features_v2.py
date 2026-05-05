import pandas as pd
import numpy as np
from ta.volatility import AverageTrueRange, BollingerBands, KeltnerChannel
from ta.momentum import RSIIndicator, ROCIndicator, StochasticOscillator
from ta.trend import ADXIndicator, CCIIndicator
from ta.volume import VolumeWeightedAveragePrice

from config import (
    ZSCORE_WINDOWS, SMA_WINDOWS, BB_WINDOW, BB_STD,
    RSI_PERIODS, ROC_PERIODS, ATR_PERIOD, ATR_RATIO_SHORT, ATR_RATIO_LONG,
    VOLUME_ZSCORE_WINDOW, ROLLING_STD_WINDOW, VWAP_WINDOW,
    BARS_PER_HOUR
)
from news_calendar import add_news_calendar_features

def compute_zscore(series, window):
    rolling_mean = series.rolling(window=window, min_periods=max(1, window // 2)).mean()
    rolling_std = series.rolling(window=window, min_periods=max(1, window // 2)).std()
    rolling_std = rolling_std.replace(0, np.nan)
    return (series - rolling_mean) / rolling_std

def compute_hurst_exponent(series, window=100, max_lag=15):
    hurst_values = pd.Series(np.nan, index=series.index)
    values = series.values
    step = BARS_PER_HOUR

    for i in range(window, len(values), step):
        window_data = values[i - window:i]
        if np.isnan(window_data).any() or np.std(window_data) == 0:
            continue

        lags = range(2, min(max_lag + 1, window // 2))
        log_lags = []
        log_rs = []

        for lag in lags:
            n_seg = len(window_data) // lag
            if n_seg < 1:
                continue
            rs_vals = []
            for seg in range(n_seg):
                segment = window_data[seg * lag:(seg + 1) * lag]
                dev = np.cumsum(segment - np.mean(segment))
                r = np.ptp(dev)
                s = np.std(segment, ddof=1)
                if s > 0:
                    rs_vals.append(r / s)
            if rs_vals:
                log_lags.append(np.log(lag))
                log_rs.append(np.log(np.mean(rs_vals)))

        if len(log_lags) >= 3:
            slope = np.polyfit(log_lags, log_rs, 1)[0]
            hurst_values.iloc[i] = np.clip(slope, 0, 1)

    hurst_values = hurst_values.ffill()
    return hurst_values

def compute_half_life(series, window=100):
    half_life_values = pd.Series(np.nan, index=series.index)
    values = series.values
    step = BARS_PER_HOUR

    for i in range(window, len(values), step):
        y = values[i - window:i]
        if np.isnan(y).any() or np.std(y) == 0:
            continue

        y_lag = y[:-1]
        delta_y = np.diff(y)

        x = np.column_stack([y_lag, np.ones(len(y_lag))])
        try:
            beta = np.linalg.lstsq(x, delta_y, rcond=None)[0]
            lam = beta[0]
            if lam < 0:
                hl = -np.log(2) / lam
                half_life_values.iloc[i] = np.clip(hl, 1, 500)
        except Exception:
            continue

    half_life_values = half_life_values.ffill()
    return half_life_values

def add_zscore_features(df):
    for w in ZSCORE_WINDOWS:
        df[f"zscore_{w}"] = compute_zscore(df["close"], w)
    return df

def add_sma_features(df):
    atr = AverageTrueRange(
        high=df["high"], low=df["low"], close=df["close"], window=ATR_PERIOD
    ).average_true_range()
    for w in SMA_WINDOWS:
        sma = df["close"].rolling(window=w).mean()
        df[f"dist_sma_{w}"] = df["close"] - sma
        df[f"dist_sma_{w}_atr"] = (df["close"] - sma) / atr.replace(0, np.nan)
    return df

def add_bollinger_features(df):
    bb = BollingerBands(close=df["close"], window=BB_WINDOW, window_dev=BB_STD)
    df["bb_pct_b"] = bb.bollinger_pband()
    df["bb_bandwidth"] = bb.bollinger_wband()
    df["bb_upper_dist"] = df["close"] - bb.bollinger_hband()
    df["bb_lower_dist"] = df["close"] - bb.bollinger_lband()
    df["bb_mid_dist"] = df["close"] - bb.bollinger_mavg()
    return df

def add_rsi_features(df):
    for period in RSI_PERIODS:
        rsi = RSIIndicator(close=df["close"], window=period).rsi()
        df[f"rsi_{period}"] = rsi
        df[f"rsi_{period}_dist50"] = rsi - 50
    return df

def add_roc_features(df):
    for period in ROC_PERIODS:
        df[f"roc_{period}"] = ROCIndicator(close=df["close"], window=period).roc()
    return df

def add_volatility_features(df):
    atr = AverageTrueRange(
        high=df["high"], low=df["low"], close=df["close"], window=ATR_PERIOD
    ).average_true_range()
    df["atr"] = atr

    atr_short = AverageTrueRange(
        high=df["high"], low=df["low"], close=df["close"], window=ATR_RATIO_SHORT
    ).average_true_range()
    atr_long = AverageTrueRange(
        high=df["high"], low=df["low"], close=df["close"], window=ATR_RATIO_LONG
    ).average_true_range()
    df["atr_ratio"] = atr_short / atr_long.replace(0, np.nan)

    returns = df["close"].pct_change()
    df["rolling_std"] = returns.rolling(window=ROLLING_STD_WINDOW).std()
    df["atr_zscore"] = compute_zscore(atr, 100)
    return df

def add_volume_features(df):
    vol_col = "tick_volume" if "tick_volume" in df.columns else "real_volume"
    if vol_col in df.columns:
        vol = df[vol_col].astype(float)
        df["volume_zscore"] = compute_zscore(vol, VOLUME_ZSCORE_WINDOW)
        
        price_move = df["close"].diff().abs()
        df["volume_efficiency"] = price_move / vol.replace(0, np.nan)
        
        typical_price = (df["high"] + df["low"] + df["close"]) / 3
        vwap = (typical_price * vol).rolling(window=100).sum() / vol.rolling(window=100).sum()
        vwap_dist = df["close"] - vwap
        df["vwap_zscore"] = compute_zscore(vwap_dist, 100)
        
        df["is_volume_spike"] = (vol > vol.rolling(50).mean() * 2.5).astype(int)
        
    return df

def add_candle_features(df):
    bar_range = (df["high"] - df["low"]).replace(0, np.nan)
    body = (df["close"] - df["open"]).abs()
    df["body_to_range"] = body / bar_range
    df["upper_wick_ratio"] = (df["high"] - df[["open", "close"]].max(axis=1)) / bar_range
    df["lower_wick_ratio"] = (df[["open", "close"]].min(axis=1) - df["low"]) / bar_range
    df["candle_dir"] = np.where(df["close"] >= df["open"], 1, -1)
    df["consec_dir"] = df["candle_dir"].groupby(
        (df["candle_dir"] != df["candle_dir"].shift()).cumsum()
    ).cumcount() + 1
    df["consec_dir"] = df["consec_dir"] * df["candle_dir"]
    return df

def add_session_features(df):
    hour = df["time"].dt.hour
    day_of_week = df["time"].dt.dayofweek
    df["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    df["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    df["dow_sin"] = np.sin(2 * np.pi * day_of_week / 5)
    df["dow_cos"] = np.cos(2 * np.pi * day_of_week / 5)
    df["session_asian"] = ((hour >= 0) & (hour < 8)).astype(int)
    df["session_london"] = ((hour >= 8) & (hour < 16)).astype(int)
    df["session_ny"] = ((hour >= 13) & (hour < 21)).astype(int)
    df["session_overlap"] = ((hour >= 13) & (hour < 16)).astype(int)
    return df

def add_range_features(df):
    bar_range = df["high"] - df["low"]
    df["range_zscore"] = compute_zscore(bar_range, 50)
    typical_price = (df["high"] + df["low"] + df["close"]) / 3
    vol_col = "tick_volume" if "tick_volume" in df.columns else "real_volume"
    if vol_col in df.columns:
        vol = df[vol_col].astype(float).replace(0, np.nan)
        vwap = (typical_price * vol).rolling(window=VWAP_WINDOW).sum() / vol.rolling(window=VWAP_WINDOW).sum()
        df["vwap_dist"] = df["close"] - vwap
        if "atr" in df.columns:
            df["vwap_dist_atr"] = df["vwap_dist"] / df["atr"].replace(0, np.nan)
    return df

def add_lag_features(df):
    for lag in [1, 2, 4, 8]:
        df[f"return_lag_{lag}"] = df["close"].pct_change(lag)
    return df

def add_hurst_features(df):
    df["hurst_100"] = compute_hurst_exponent(df["close"], window=100, max_lag=15)
    df["is_mean_reverting"] = (df["hurst_100"] < 0.45).astype(float)
    df["hurst_dist_05"] = 0.5 - df["hurst_100"]
    return df

def add_half_life_features(df):
    df["half_life_100"] = compute_half_life(df["close"], window=100)
    df["half_life_zscore"] = compute_zscore(df["half_life_100"], 200)
    return df

def add_adx_regime_features(df):
    adx = ADXIndicator(high=df["high"], low=df["low"], close=df["close"], window=14)
    df["adx"] = adx.adx()
    df["adx_pos"] = adx.adx_pos()
    df["adx_neg"] = adx.adx_neg()
    df["regime_ranging"] = (df["adx"] < 20).astype(int)
    df["regime_trending"] = (df["adx"] >= 25).astype(int)
    df["regime_strong_trend"] = (df["adx"] >= 40).astype(int)
    df["di_spread"] = df["adx_pos"] - df["adx_neg"]
    df["di_spread_change"] = df["di_spread"].diff(3)
    return df

def add_cci_features(df):
    for period in [14, 20]:
        cci = CCIIndicator(
            high=df["high"], low=df["low"], close=df["close"], window=period
        ).cci()
        df[f"cci_{period}"] = cci
        df[f"cci_{period}_extreme"] = (cci.abs() > 100).astype(int)
    return df

def add_stochastic_features(df):
    stoch = StochasticOscillator(
        high=df["high"], low=df["low"], close=df["close"],
        window=14, smooth_window=3
    )
    df["stoch_k"] = stoch.stoch()
    df["stoch_d"] = stoch.stoch_signal()
    df["stoch_diff"] = df["stoch_k"] - df["stoch_d"]
    df["stoch_oversold"] = (df["stoch_k"] < 20).astype(int)
    df["stoch_overbought"] = (df["stoch_k"] > 80).astype(int)
    return df

def add_keltner_features(df):
    try:
        kc = KeltnerChannel(
            high=df["high"], low=df["low"], close=df["close"],
            window=20, window_atr=14
        )
        kc_high = kc.keltner_channel_hband()
        kc_low = kc.keltner_channel_lband()
        kc_mid = kc.keltner_channel_mband()
        kc_range = (kc_high - kc_low).replace(0, np.nan)
        df["keltner_pct"] = (df["close"] - kc_low) / kc_range
        df["keltner_dist_mid"] = df["close"] - kc_mid
        if "bb_bandwidth" in df.columns:
            bb = BollingerBands(close=df["close"], window=BB_WINDOW, window_dev=BB_STD)
            bb_upper = bb.bollinger_hband()
            bb_lower = bb.bollinger_lband()
            df["squeeze_on"] = ((bb_upper < kc_high) & (bb_lower > kc_low)).astype(int)
    except Exception:
        pass
    return df

def add_multi_timeframe_features(df):
    close = df["close"]
    df["ema_h1"] = close.ewm(span=4, adjust=False).mean()
    df["trend_h1"] = np.where(close > df["ema_h1"], 1, -1)
    df["ema_h4"] = close.ewm(span=16, adjust=False).mean()
    df["trend_h4"] = np.where(close > df["ema_h4"], 1, -1)
    price_accel = close.diff().diff().abs()
    atr_accel = df["atr"].diff().abs() if "atr" in df.columns else close.diff().abs()
    df["blowoff_index"] = price_accel / (atr_accel + 1e-9)
    df["mtf_alignment"] = (df["trend_h1"] == df["trend_h4"]).astype(int)
    h4_high = df["high"].rolling(window=16).max()
    h4_low = df["low"].rolling(window=16).min()
    h4_range = (h4_high - h4_low).replace(0, np.nan)
    df["h4_position"] = (close - h4_low) / h4_range
    return df

def add_autocorrelation_features(df):
    returns = df["close"].pct_change()
    for lag in [1, 3, 6]:
        shifted = returns.shift(lag)
        rolling_corr = returns.rolling(window=50, min_periods=20).corr(shifted)
        df[f"autocorr_{lag}"] = rolling_corr
    return df

def add_momentum_exhaustion_features(df):
    close = df["close"]
    rolling_high = close.rolling(window=20).max()
    df["price_at_high"] = (close >= rolling_high * 0.999).astype(int)
    rolling_low = close.rolling(window=20).min()
    df["price_at_low"] = (close <= rolling_low * 1.001).astype(int)
    rsi = RSIIndicator(close=close, window=14).rsi()
    rsi_high = rsi.rolling(window=20).max()
    rsi_low = rsi.rolling(window=20).min()
    df["bearish_divergence"] = (df["price_at_high"] & (rsi < rsi_high - 5)).astype(int)
    df["bullish_divergence"] = (df["price_at_low"] & (rsi > rsi_low + 5)).astype(int)
    df["momentum_divergence"] = (df["bearish_divergence"] | df["bullish_divergence"]).astype(int)
    df["rsi_acceleration"] = rsi.diff().diff()
    return df

def add_microstructure_features(df):
    net_move = (df["close"] - df["close"].shift(10)).abs()
    total_move = (df["close"].diff().abs()).rolling(window=10).sum()
    df["efficiency_ratio"] = net_move / total_move.replace(0, np.nan)
    if "tick_volume" in df.columns:
        vol = df["tick_volume"].astype(float).replace(0, np.nan)
        df["amihud_illiquidity"] = df["close"].pct_change().abs() / vol
        df["amihud_illiquidity"] = df["amihud_illiquidity"].clip(0, df["amihud_illiquidity"].quantile(0.99))
    df["parkinson_vol"] = np.sqrt((1 / (4 * np.log(2))) * (np.log(df["high"] / df["low"].replace(0, np.nan)) ** 2)).rolling(window=20).mean()
    log_hl = np.log(df["high"] / df["low"].replace(0, np.nan)) ** 2
    log_co = np.log(df["close"] / df["open"].replace(0, np.nan)) ** 2
    df["garman_klass_vol"] = np.sqrt((0.5 * log_hl - (2 * np.log(2) - 1) * log_co).rolling(window=20).mean())
    return df

def add_antigravity_features(df):
    df["swing_high"] = df["high"].rolling(window=20).max().shift(1)
    df["swing_low"] = df["low"].rolling(window=20).min().shift(1)
    df["is_sweep_high"] = ((df["high"] > df["swing_high"]) & (df["close"] < df["swing_high"])).astype(int)
    df["is_sweep_low"] = ((df["low"] < df["swing_low"]) & (df["close"] > df["swing_low"])).astype(int)
    df["fvg_long"] = (df["low"] > df["high"].shift(2)).astype(int)
    df["fvg_short"] = (df["high"] < df["low"].shift(2)).astype(int)
    df["ema_8"] = df["close"].ewm(span=8, adjust=False).mean()
    df["ema_21"] = df["close"].ewm(span=21, adjust=False).mean()
    df["ema_cross"] = (df["ema_8"] > df["ema_21"]).astype(int)
    return df

def engineer_features_v2(df, verbose=False):
    if verbose: print("\n[INFO] Engineering V2 features (advanced)...")
    original_cols = set(df.columns)

    df = add_zscore_features(df)
    df = add_sma_features(df)
    df = add_bollinger_features(df)
    df = add_rsi_features(df)
    df = add_roc_features(df)
    df = add_volatility_features(df)
    df = add_volume_features(df)
    df = add_candle_features(df)
    df = add_session_features(df)
    df = add_range_features(df)
    df = add_lag_features(df)
    df = add_adx_regime_features(df)
    df = add_cci_features(df)
    df = add_stochastic_features(df)
    df = add_keltner_features(df)
    df = add_multi_timeframe_features(df)
    df = add_autocorrelation_features(df)
    df = add_momentum_exhaustion_features(df)
    df = add_microstructure_features(df)
    df = add_antigravity_features(df)
    df = add_hurst_features(df)
    df = add_half_life_features(df)
    df = add_news_calendar_features(df)

    new_cols = set(df.columns) - original_cols
    df = df.replace([np.inf, -np.inf], np.nan)
    return df, sorted(list(new_cols))

def get_feature_columns(df):
    non_feature = {"time", "open", "high", "low", "close", "tick_volume", "real_volume", "spread", "label", "index", "tp_price", "sl_price"}
    return [c for c in df.columns if c not in non_feature]

if __name__ == "__main__":
    print("Features V2 module loaded. Run via run_pipeline.py")