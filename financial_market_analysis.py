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
        # stock_zh_index_daily returns: date, open, high, low, close, volume
        df = ak.stock_zh_index_daily(symbol="sh000300")
        
        # Convert date to datetime
        df['date'] = pd.to_datetime(df['date'])
        
        # Filter range
        mask = (df['date'] >= pd.to_datetime(start_date)) & (df['date'] <= pd.to_datetime(end_date))
        df_filtered = df.loc[mask].copy()
        
        # Ensure numeric columns are floats
        numeric_cols = ['open', 'high', 'low', 'close', 'volume']
        for col in numeric_cols:
            df_filtered[col] = pd.to_numeric(df_filtered[col], errors='coerce')
            
        print(f"Fetched {len(df_filtered)} market records.")
        return df_filtered
    except Exception as e:
        print(f"Error fetching data: {e}")
        return None

def analyze_strategy():
    print("Starting Financial Market Analysis...")
    
    # 1. Load News Metrics
    try:
        news_df = pd.read_csv('herd_effect_results.csv')
        news_df['date'] = pd.to_datetime(news_df['date'])
        print(f"Loaded {len(news_df)} news metric records.")
    except FileNotFoundError:
        print("Error: herd_effect_results.csv not found.")
        return

    # 2. Fetch Market Data
    # Match the date range of news data
    start_date = news_df['date'].min().strftime('%Y-%m-%d')
    end_date = news_df['date'].max().strftime('%Y-%m-%d')
    
    # Extend end_date slightly to ensure we catch the last trading days if news is up to Dec 31
    # Actually, 2024-12-31 is fine.
    
    market_df = fetch_market_data(start_date, end_date)
    
    if market_df is None or market_df.empty:
        print("Market data is empty. Cannot proceed.")
        return

    # 3. Merge Data
    # Left join on market data (trading days) to align with trading strategy
    # Or Outer join to see all days? Strategy only executes on trading days.
    merged_df = pd.merge(market_df, news_df, on='date', how='left')
    
    # Fill missing news metrics
    # If no news on a trading day, assume 0 density? 
    # Or forward fill from previous day (news effect persists)?
    # Let's use 0 for now (no news = no herd).
    merged_df['text_herding_density'] = merged_df['text_herding_density'].fillna(0)
    merged_df['text_herding_clustering'] = merged_df['text_herding_clustering'].fillna(0)
    
    # 4. Calculate Returns
    merged_df['daily_return'] = merged_df['close'].pct_change()
    merged_df['abs_return'] = merged_df['daily_return'].abs()
    
    # 5. Correlation Analysis
    # We want to check if Today's Density correlates with Tomorrow's Return?
    # Or Today's Density with Today's Volatility?
    
    # Create shifted columns for predictive analysis (Density(t) -> Return(t+1))
    merged_df['next_return'] = merged_df['daily_return'].shift(-1)
    merged_df['next_abs_return'] = merged_df['abs_return'].shift(-1)
    
    print(f"\n--- Correlation Analysis (Significance Check) ---")
    
    # 5.1 Same Day Correlation
    corr_ret = merged_df['daily_return'].corr(merged_df['text_herding_density'])
    corr_vol = merged_df['abs_return'].corr(merged_df['text_herding_density'])
    print(f"[Same Day] Density vs Return: {corr_ret:.4f}")
    
    # 5.2 Predictive Correlation (Density(t) vs Return(t+1))
    # This tests if today's herding predicts tomorrow's market
    pred_corr_ret = merged_df['text_herding_density'].corr(merged_df['next_return'])
    pred_corr_vol = merged_df['text_herding_density'].corr(merged_df['next_abs_return'])
    print(f"[Predictive] Density(t) vs Return(t+1): {pred_corr_ret:.4f}")
    print(f"[Predictive] Density(t) vs Volatility(t+1): {pred_corr_vol:.4f}")
    
    # 5.3 Clustering Coefficient Analysis
    # Clustering might be a better measure of "local cliques" than overall density
    corr_clus_ret = merged_df['text_herding_clustering'].corr(merged_df['next_return'])
    print(f"[Predictive] Clustering(t) vs Return(t+1): {corr_clus_ret:.4f}")

    # 5.4 Conditional Analysis (Event Study)
    # Correlation is linear. Relationships might be non-linear (only matters when extreme).
    # Compare average Next-Day Return when Density is High vs Low.
    
    # Use 80th percentile or fixed 0.7 if 80th is 1.0
    high_threshold = merged_df['text_herding_density'].quantile(0.80)
    if high_threshold == 1.0:
        high_threshold = 0.8 # Force a lower threshold to capture "high but not just 1.0" or include 1.0
        
    low_threshold = merged_df['text_herding_density'].quantile(0.20)
    
    # Use >= for high to include the max values
    avg_ret_high_herd = merged_df[merged_df['text_herding_density'] >= high_threshold]['next_return'].mean()
    avg_ret_low_herd = merged_df[merged_df['text_herding_density'] <= low_threshold]['next_return'].mean()
    
    print(f"\n--- Event Study (Non-Linearity Check) ---")
    print(f"High Herd Threshold: >= {high_threshold:.4f}")
    print(f"Low Herd Threshold: <= {low_threshold:.4f}")
    print(f"Avg Next-Day Return after HIGH Herding: {avg_ret_high_herd*100:.4f}%")
    print(f"Avg Next-Day Return after LOW Herding:  {avg_ret_low_herd*100:.4f}%")
    
    diff = avg_ret_high_herd - avg_ret_low_herd
    print(f"Difference: {diff*100:.4f}% (Positive means Herding predicts Rises)")

    # 6. Simple Strategy Backtest
    # Hypothesis: High Herd Effect -> Risk of Reversal/Crash -> Sell/Avoid
    # Rule: If Density(T-1) > 90th Percentile, Position(T) = 0 (Cash). Else Position(T) = 1 (Long).
    
    # Shift density to use Yesterday's news for Today's trade
    merged_df['prev_density'] = merged_df['text_herding_density'].shift(1)
    
    # Calculate dynamic threshold (or static for simplicity)
    # Using 0.7 to capture the high density events (approx top 25%)
    threshold = 0.7
    print(f"\n--- Strategy Backtest ---")
    print(f"Herding Density Threshold (Fixed): {threshold:.4f}")
    
    # Signal: 0 if High Herd, 1 if Low/Normal Herd
    merged_df['signal'] = np.where(merged_df['prev_density'] > threshold, 0, 1)
    
    avoid_days = len(merged_df[merged_df['signal'] == 0])
    total_trading_days = len(merged_df.dropna(subset=['daily_return']))
    print(f"Strategy avoids market on {avoid_days} out of {total_trading_days} trading days.")
    
    # Strategy Return
    merged_df['strategy_return'] = merged_df['signal'] * merged_df['daily_return']
    
    # Cumulative Returns
    merged_df['cumulative_market_return'] = (1 + merged_df['daily_return']).cumprod()
    merged_df['cumulative_strategy_return'] = (1 + merged_df['strategy_return']).cumprod()
    
    # Performance Metrics
    market_total_ret = merged_df['cumulative_market_return'].iloc[-1] - 1
    strategy_total_ret = merged_df['cumulative_strategy_return'].iloc[-1] - 1
    
    print(f"Market Total Return: {market_total_ret*100:.2f}%")
    print(f"Strategy Total Return: {strategy_total_ret*100:.2f}%")
    
    # Save Results
    merged_df.to_csv('strategy_backtest_data.csv', index=False)
    print("Saved merged data to strategy_backtest_data.csv")
    
    # 7. Visualization
    plt.figure(figsize=(14, 8))
    
    # Plot 1: Equity Curve
    plt.subplot(2, 1, 1)
    plt.plot(merged_df['date'], merged_df['cumulative_market_return'], label='沪深300基准 (Benchmark)', color='gray', alpha=0.7)
    plt.plot(merged_df['date'], merged_df['cumulative_strategy_return'], label='羊群效应规避策略 (Strategy)', color='red', linewidth=2)
    plt.title(f'策略回测：基于新闻共现网络密度的择时 (2024)\nStrategy Return: {strategy_total_ret*100:.2f}% vs Market: {market_total_ret*100:.2f}%')
    plt.ylabel('Cumulative Return (1.0 = Initial)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Plot 2: Density & Signals
    plt.subplot(2, 1, 2)
    plt.bar(merged_df['date'], merged_df['text_herding_density'], label='Network Density (Herd Effect)', color='blue', alpha=0.5)
    plt.axhline(y=threshold, color='orange', linestyle='--', label=f'Threshold ({threshold})')
    
    # Mark "Avoid" periods
    # Use fill_between to highlight days where we are in Cash (Signal=0)
    # We are in Cash on Day T if prev_density > threshold
    # So we highlight Day T
    
    # Create a boolean mask for Signal=0
    mask_avoid = merged_df['signal'] == 0
    # We can't easily use fill_between with a mask on dates directly in all matplotlib versions, 
    # but we can scatter plot the "Avoid" points or just leave the bar chart.
    # Let's highlight the high density bars red.
    
    # Identify high density days (that cause NEXT day avoid)
    high_density_dates = merged_df[merged_df['text_herding_density'] > threshold]['date']
    # plt.scatter(high_density_dates, [threshold]*len(high_density_dates), color='red', zorder=5, label='High Herd Event')
    
    plt.ylabel('Network Density')
    plt.xlabel('Date')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('strategy_backtest_result.png', dpi=300)
    print("Backtest plot saved to strategy_backtest_result.png")

if __name__ == "__main__":
    analyze_strategy()
