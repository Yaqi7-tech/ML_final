import akshare as ak
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
import numpy as np

# Configure Chinese font
matplotlib.rcParams['font.sans-serif'] = ['SimHei']
matplotlib.rcParams['axes.unicode_minus'] = False

def fetch_market_data(start_date, end_date):
    """
    Fetch CSI 300 (sh000300) daily data from Akshare.
    """
    print("Fetching CSI 300 data from Akshare...")
    try:
        df = ak.stock_zh_index_daily(symbol="sh000300")
        df['date'] = pd.to_datetime(df['date'])
        mask = (df['date'] >= pd.to_datetime(start_date)) & (df['date'] <= pd.to_datetime(end_date))
        df_filtered = df.loc[mask].copy()
        numeric_cols = ['open', 'high', 'low', 'close', 'volume']
        for col in numeric_cols:
            df_filtered[col] = pd.to_numeric(df_filtered[col], errors='coerce')
        print(f"Fetched {len(df_filtered)} market records.")
        return df_filtered
    except Exception as e:
        print(f"Error fetching data: {e}")
        return None

def analyze_sentiment_strategy():
    print("Starting Sentiment-Enhanced Strategy Analysis...")
    
    # 1. Load Data
    try:
        # Load the consolidated dual-factor results
        news_merged = pd.read_csv('dual_factor_herding_results.csv')
        news_merged['date'] = pd.to_datetime(news_merged['date'])
        print(f"Loaded {len(news_merged)} dual-factor records.")
        
    except FileNotFoundError as e:
        print(f"Error: File not found - {e}")
        return

    # 2. Fetch Market Data
    start_date = news_merged['date'].min().strftime('%Y-%m-%d')
    end_date = news_merged['date'].max().strftime('%Y-%m-%d')
    market_df = fetch_market_data(start_date, end_date)
    
    if market_df is None or market_df.empty:
        print("Market data is empty. Cannot proceed.")
        return

    # 3. Merge All Data
    merged_df = pd.merge(market_df, news_merged, on='date', how='left')
    
    # Fill missing
    merged_df['density'] = merged_df['density'].fillna(0)
    merged_df['sentiment_score'] = merged_df['sentiment_score'].fillna(method='ffill') # Assume sentiment persists
    
    # 4. Calculate Market Returns
    merged_df['daily_return'] = merged_df['close'].pct_change()
    merged_df['cumulative_market_return'] = (1 + merged_df['daily_return']).cumprod()
    
    # 5. Define Strategies
    
    # Shift metrics to use T-1 info for T trade
    merged_df['prev_density'] = merged_df['density'].shift(1)
    merged_df['prev_sentiment'] = merged_df['sentiment_score'].shift(1)
    
    # Determine Thresholds
    # Herd Density Threshold: 80th percentile (High attention)
    density_threshold = merged_df['density'].quantile(0.80)
    if density_threshold == 1.0: density_threshold = 0.8
    
    # Sentiment Threshold: Median (Below median = Relatively Negative)
    # Since People's Daily is mostly positive, we use relative negativity (below median or mean)
    sentiment_threshold = merged_df['sentiment_score'].median()
    
    print(f"Density Threshold: > {density_threshold:.4f}")
    print(f"Sentiment Threshold: < {sentiment_threshold:.4f} (Median)")

    # --- Regime Analysis ---
    # Define 4 Regimes
    # 1. High Dens, Low Sent (Panic Herd?)
    # 2. High Dens, High Sent (Good News Herd?)
    # 3. Low Dens, Low Sent
    # 4. Low Dens, High Sent
    
    r1_mask = (merged_df['prev_density'] > density_threshold) & (merged_df['prev_sentiment'] < sentiment_threshold)
    r2_mask = (merged_df['prev_density'] > density_threshold) & (merged_df['prev_sentiment'] >= sentiment_threshold)
    r3_mask = (merged_df['prev_density'] <= density_threshold) & (merged_df['prev_sentiment'] < sentiment_threshold)
    r4_mask = (merged_df['prev_density'] <= density_threshold) & (merged_df['prev_sentiment'] >= sentiment_threshold)
    
    print("\n--- Regime Analysis (Next Day Return) ---")
    print(f"{'Regime':<35} {'Count':<5} {'Avg Return':<10} {'Win Rate':<10}")
    
    def print_regime(name, mask):
        subset = merged_df[mask]
        if len(subset) == 0:
            print(f"{name:<35} {0:<5} {'N/A':<10} {'N/A':<10}")
            return
        avg_ret = subset['daily_return'].mean()
        win_rate = len(subset[subset['daily_return'] > 0]) / len(subset)
        print(f"{name:<35} {len(subset):<5} {avg_ret*100:6.3f}% {win_rate*100:6.1f}%")
        
    print_regime("1. High Dens + Low Sent (Panic?)", r1_mask)
    print_regime("2. High Dens + High Sent (Mania?)", r2_mask)
    print_regime("3. Low Dens + Low Sent", r3_mask)
    print_regime("4. Low Dens + High Sent", r4_mask)
    
    # --- Strategy 1: Original (Avoid High Density) ---
    # If High Density -> Cash (Signal=0). Else Long (Signal=1).
    merged_df['signal_orig'] = np.where(merged_df['prev_density'] > density_threshold, 0, 1)
    merged_df['ret_orig'] = merged_df['signal_orig'] * merged_df['daily_return']
    merged_df['cum_ret_orig'] = (1 + merged_df['ret_orig']).cumprod()
    
    # --- Strategy 2: Sentiment-Adjusted (Avoid High Density + Negative Sentiment) ---
    # Logic: High Density is only bad if Sentiment is 'Negative' (Relatively Low).
    # If High Density + High Sentiment -> It's a Good News Rally -> Stay Long (Signal=1).
    # If High Density + Low Sentiment -> It's a Panic/Bad News -> Avoid (Signal=0).
    
    conditions_2 = [
        (merged_df['prev_density'] > density_threshold) & (merged_df['prev_sentiment'] < sentiment_threshold), # Bad Herd
    ]
    # Default is 1 (Long). If Bad Herd -> 0 (Cash).
    merged_df['signal_new'] = np.where(conditions_2[0], 0, 1)
    merged_df['ret_new'] = merged_df['signal_new'] * merged_df['daily_return']
    merged_df['cum_ret_new'] = (1 + merged_df['ret_new']).cumprod()
    
    # --- Strategy 3: Contrarian Sentiment (Avoid High Density + Positive Sentiment) ---
    # Data shows High Density + High Sentiment has NEGATIVE return (-0.125%).
    # High Density + Low Sentiment has POSITIVE return (+0.285%).
    # So we should AVOID High Density + High Sentiment.
    
    conditions_3 = [
        (merged_df['prev_density'] > density_threshold) & (merged_df['prev_sentiment'] >= sentiment_threshold), # Euphoria Herd
    ]
    merged_df['signal_contrarian'] = np.where(conditions_3[0], 0, 1)
    merged_df['ret_contrarian'] = merged_df['signal_contrarian'] * merged_df['daily_return']
    merged_df['cum_ret_contrarian'] = (1 + merged_df['ret_contrarian']).cumprod()
    
    # 6. Performance Metrics
    def calc_metrics(series):
        total_ret = series.iloc[-1] - 1
        ann_ret = (1 + total_ret) ** (252/len(series)) - 1
        vol = series.pct_change().std() * np.sqrt(252)
        sharpe = (ann_ret - 0.02) / vol if vol != 0 else 0
        
        # Max Drawdown
        cum_max = series.cummax()
        drawdown = (series - cum_max) / cum_max
        max_dd = drawdown.min()
        
        return total_ret, ann_ret, sharpe, max_dd

    m_tot, m_ann, m_shp, m_mdd = calc_metrics(merged_df['cumulative_market_return'])
    s1_tot, s1_ann, s1_shp, s1_mdd = calc_metrics(merged_df['cum_ret_orig'])
    s2_tot, s2_ann, s2_shp, s2_mdd = calc_metrics(merged_df['cum_ret_new'])
    s3_tot, s3_ann, s3_shp, s3_mdd = calc_metrics(merged_df['cum_ret_contrarian'])
    
    print("\n--- Performance Comparison (2024) ---")
    print(f"{'Strategy':<30} {'Total Ret':<10} {'Ann Ret':<10} {'Sharpe':<8} {'MaxDD':<8}")
    print("-" * 75)
    print(f"{'Benchmark (CSI 300)':<30} {m_tot*100:6.2f}% {m_ann*100:6.2f}% {m_shp:6.2f} {m_mdd*100:6.2f}%")
    print(f"{'Orig (Avoid High Dens)':<30} {s1_tot*100:6.2f}% {s1_ann*100:6.2f}% {s1_shp:6.2f} {s1_mdd*100:6.2f}%")
    print(f"{'Naive (Avoid Panic)':<30} {s2_tot*100:6.2f}% {s2_ann*100:6.2f}% {s2_shp:6.2f} {s2_mdd*100:6.2f}%")
    print(f"{'Contrarian (Avoid Euphoria)':<30} {s3_tot*100:6.2f}% {s3_ann*100:6.2f}% {s3_shp:6.2f} {s3_mdd*100:6.2f}%")
    
    # 7. Visualization
    plt.figure(figsize=(12, 6))
    plt.plot(merged_df['date'], merged_df['cumulative_market_return'], label='Benchmark (沪深300)', color='gray', alpha=0.5, linestyle='--')
    # plt.plot(merged_df['date'], merged_df['cum_ret_orig'], label='原始策略', color='blue', alpha=0.5)
    plt.plot(merged_df['date'], merged_df['cum_ret_new'], label='朴素策略 (规避恐慌)', color='green', alpha=0.8)
    plt.plot(merged_df['date'], merged_df['cum_ret_contrarian'], label='逆向策略 (规避狂热)', color='red', linewidth=2.5)
    
    plt.title('策略回测对比：引入情感极性的羊群效应择时 (2024)')
    plt.ylabel('累计净值 (Cumulative Wealth)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('strategy_backtest_sentiment_result.png', dpi=300)
    print("Plot saved to strategy_backtest_sentiment_result.png")
    
    # Save Data
    merged_df.to_csv('strategy_backtest_sentiment_data.csv', index=False)

if __name__ == "__main__":
    analyze_sentiment_strategy()
