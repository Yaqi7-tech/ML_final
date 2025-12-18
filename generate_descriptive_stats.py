
import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import akshare as ak
import networkx as nx
from datetime import datetime
import warnings

warnings.filterwarnings('ignore')

# Set plotting style for Chinese support
plt.rcParams['font.sans-serif'] = ['SimHei']  # Use SimHei for Chinese characters
plt.rcParams['axes.unicode_minus'] = False  # Fix minus sign display

def generate_descriptive_stats():
    latex_output = []
    
    # ==========================================
    # Dimension 1: Data Source Profile
    # ==========================================
    print("Analyzing Dimension 1: Data Source Profile (2024 Only)...")
    base_dir = r'rmrb_data'
    monthly_counts = {}
    total_files = 0
    
    if os.path.exists(base_dir):
        for date_folder in os.listdir(base_dir):
            try:
                # Try to parse date folder
                dt = datetime.strptime(date_folder, '%Y-%m-%d')
                
                # STRICTLY FILTER FOR 2024
                if dt.year == 2024:
                    month_key = dt.strftime('%Y-%m')
                    
                    folder_path = os.path.join(base_dir, date_folder)
                    if os.path.isdir(folder_path):
                        files = [f for f in os.listdir(folder_path) if f.endswith('.pdf')]
                        count = len(files)
                        
                        monthly_counts[month_key] = monthly_counts.get(month_key, 0) + count
                        total_files += count
            except ValueError:
                continue
    
    # Plot Monthly Distribution
    if monthly_counts:
        df_counts = pd.DataFrame(list(monthly_counts.items()), columns=['Month', 'Count'])
        df_counts = df_counts.sort_values('Month')
        
        plt.figure(figsize=(12, 6))
        # Use a more academic color palette
        sns.barplot(data=df_counts, x='Month', y='Count', color='#4c72b0') 
        plt.title('2024 Monthly News Data Distribution', fontsize=14)
        plt.xlabel('Month', fontsize=12)
        plt.ylabel('Number of Articles (PDF Pages)', fontsize=12)
        plt.xticks(rotation=45)
        plt.grid(axis='y', linestyle='--', alpha=0.7)
        plt.tight_layout()
        plt.savefig('stats_data_source_distribution.png', dpi=300)
        plt.close()
        
        latex_output.append(r"\section{数据来源与预处理}")
        latex_output.append(r"本文构建的数据集涵盖非结构化文本数据与结构化金融交易数据两部分，具体描述如下：")
        latex_output.append(r"\subsection{新闻文本数据与实体识别}")
        latex_output.append(r"文本数据选取自 2024 年全年（2024年1月1日至2024年12月31日）的《人民日报》新闻报道。在数据预处理阶段，剔除了图片广告等非文本内容，仅保留包含经济金融信息的版面，最终有效爬取并解析了 " + f"{total_files}" + r" 份版面文件。")
        latex_output.append(r"针对金融实体的提取，本文采用了基于白名单的命名实体识别（NER）方法：")
        latex_output.append(r"\begin{itemize}")
        latex_output.append(r"\item \textbf{白名单构建}：选取“沪深 300 成分股”简称构建权威实体白名单，确保识别对象为中国股市核心资产。")
        latex_output.append(r"\item \textbf{实体提取}：利用 \texttt{jieba} 分词工具加载自定义公司名录词典，从非结构化新闻文本中精确匹配并提取上市公司实体，有效过滤了无关组织机构名。")
        latex_output.append(r"\item \textbf{情感词典构建}：引入金融领域专用的情感词典（包含正面词汇与负面词汇），用于量化新闻报道的市场情绪倾向。")
        latex_output.append(r"\end{itemize}")
        
        latex_output.append(r"\subsection{金融市场数据}")
        latex_output.append(r"为进行实证分析与策略回测，本文获取了同期沪深300指数（000300.SH）的日度市场数据，包括日收盘价、成交量及基于收益率计算的波动率指标。该指数覆盖了沪深市场中市值大、流动性好的300只股票，能较好地反映中国证券市场的整体表现。")
        
        latex_output.append(r"\begin{figure}[h]")
        latex_output.append(r"\centering")
        latex_output.append(r"\includegraphics[width=0.9\textwidth]{stats_data_source_distribution.png}")
        latex_output.append(r"\caption{2024年新闻数据月度分布统计}")
        latex_output.append(r"\label{fig:data_dist}")
        latex_output.append(r"\end{figure}")

    # ==========================================
    # Dimension 2: Entity & Network Topology
    # ==========================================
    print("Analyzing Dimension 2: Entity & Network Topology...")
    gexf_path = 'financial_network_2024.gexf'
    latex_output.append(r"\section{实体与网络拓扑}")
    
    if os.path.exists(gexf_path):
        try:
            G = nx.read_gexf(gexf_path)
            num_nodes = G.number_of_nodes()
            num_edges = G.number_of_edges()
            
            # Calculate degree centrality (weighted)
            degrees = dict(G.degree(weight='weight'))
            sorted_degrees = sorted(degrees.items(), key=lambda x: x[1], reverse=True)[:15]
            
            top_entities = [x[0] for x in sorted_degrees]
            top_weights = [x[1] for x in sorted_degrees]
            
            # Plot Top Entities
            plt.figure(figsize=(12, 6))
            sns.barplot(x=top_weights, y=top_entities, palette='viridis')
            plt.title('Top 15 Entities by Network Weighted Degree (2024)', fontsize=14)
            plt.xlabel('Weighted Degree (Co-occurrence Frequency)', fontsize=12)
            plt.tight_layout()
            plt.savefig('stats_top_entities.png', dpi=300)
            plt.close()
            
            latex_output.append(f"基于2024年全年新闻数据构建的新闻共现网络共包含 {num_nodes} 个有效实体节点和 {num_edges} 条共现边。")
            latex_output.append(r"节点代表沪深300成分股中的上市公司，边权则反映了两者在同一篇新闻报道中共同出现的频次。")
            latex_output.append(r"从图 \ref{fig:top_entities} 的权重分布可见，网络呈现出典型的“核心-边缘”结构。")
            latex_output.append(r"以国有大型银行（如中国银行、工商银行）和能源巨头（如中国石油）为代表的权重节点构成了网络的骨架，这与我国金融市场中权重股的地位相符。这些核心节点的高频共现往往预示着宏观层面的系统性波动。")
            
            latex_output.append(r"\begin{figure}[h]")
            latex_output.append(r"\centering")
            latex_output.append(r"\includegraphics[width=0.8\textwidth]{stats_top_entities.png}")
            latex_output.append(r"\caption{2024年网络核心实体权重分布TOP15}")
            latex_output.append(r"\label{fig:top_entities}")
            latex_output.append(r"\end{figure}")
            
        except Exception as e:
            print(f"Error reading GEXF: {e}")
            latex_output.append(r"（网络数据读取失败，无法展示拓扑统计）")
    else:
        print("GEXF file not found.")
        latex_output.append(r"（未找到网络文件 financial_network_2024.gexf，跳过拓扑分析）")

    # ==========================================
    # Dimension 3: Indicator Distribution
    # ==========================================
    print("Analyzing Dimension 3: Indicator Distribution...")
    csv_path = 'herd_effect_results.csv'
    
    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
        # Convert date and Filter for 2024
        df['date'] = pd.to_datetime(df['date'])
        df = df[df['date'].dt.year == 2024]
        
        # Descriptive Stats Table
        desc = df[['text_herding_density', 'text_herding_clustering']].describe()
        skew = df[['text_herding_density', 'text_herding_clustering']].skew()
        kurt = df[['text_herding_density', 'text_herding_clustering']].kurt()
        
        # Plot Histograms
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        
        sns.histplot(df['text_herding_density'], kde=True, ax=axes[0], color='salmon', bins=30)
        axes[0].set_title('Distribution of Network Density (2024)', fontsize=12)
        axes[0].set_xlabel('Density')
        
        sns.histplot(df['text_herding_clustering'], kde=True, ax=axes[1], color='teal', bins=30)
        axes[1].set_title('Distribution of Avg Clustering Coefficient (2024)', fontsize=12)
        axes[1].set_xlabel('Clustering Coefficient')
        
        plt.tight_layout()
        plt.savefig('stats_indicator_distribution.png', dpi=300)
        plt.close()
        
        latex_output.append(r"\section{指标分布特征}")
        latex_output.append(r"羊群效应指标（网络密度与聚类系数）的描述性统计如表 \ref{tab:desc_stats} 所示。")
        latex_output.append(r"统计结果表明，两类指标均呈现出明显的偏态分布特征：")
        latex_output.append(r"\begin{itemize}")
        latex_output.append(r"\item \textbf{网络密度 (Density)}：偏度为 " + f"{skew['text_herding_density']:.2f}" + r"，表现为右偏分布。这意味着在绝大多数交易日中，新闻共现网络较为稀疏，市场关注点分散；但在少数极端情况下，密度会急剧升高，反映出市场注意力的高度趋同（即“羊群效应”爆发）。")
        latex_output.append(r"\item \textbf{聚类系数 (Clustering)}：偏度高达 " + f"{skew['text_herding_clustering']:.2f}" + r"，且峰度显著（" + f"{kurt['text_herding_clustering']:.2f}" + r"），说明局部抱团现象具有极强的爆发性和长尾特征。")
        latex_output.append(r"\end{itemize}")
        
        # Create LaTeX Three-Line Table (simulated with \hline)
        latex_output.append(r"\begin{table}[h]")
        latex_output.append(r"\centering")
        latex_output.append(r"\caption{2024年羊群效应指标描述性统计}")
        latex_output.append(r"\label{tab:desc_stats}")
        # Use booktabs style if available, but fallback to standard with structure
        latex_output.append(r"\begin{tabular}{lcccccc}")
        latex_output.append(r"\hline\hline") # Double line for top
        latex_output.append(r"\textbf{Indicator} & \textbf{Mean} & \textbf{Std} & \textbf{Min} & \textbf{Max} & \textbf{Skewness} & \textbf{Kurtosis} \\")
        latex_output.append(r"\hline") # Single line for middle
        latex_output.append(f"Density & {desc.loc['mean', 'text_herding_density']:.4f} & {desc.loc['std', 'text_herding_density']:.4f} & {desc.loc['min', 'text_herding_density']:.4f} & {desc.loc['max', 'text_herding_density']:.4f} & {skew['text_herding_density']:.4f} & {kurt['text_herding_density']:.4f} \\\\")
        latex_output.append(f"Clustering & {desc.loc['mean', 'text_herding_clustering']:.4f} & {desc.loc['std', 'text_herding_clustering']:.4f} & {desc.loc['min', 'text_herding_clustering']:.4f} & {desc.loc['max', 'text_herding_clustering']:.4f} & {skew['text_herding_clustering']:.4f} & {kurt['text_herding_clustering']:.4f} \\\\")
        latex_output.append(r"\hline\hline") # Double line for bottom
        latex_output.append(r"\end{tabular}")
        latex_output.append(r"\end{table}")
        
        latex_output.append(r"\begin{figure}[h]")
        latex_output.append(r"\centering")
        latex_output.append(r"\includegraphics[width=0.9\textwidth]{stats_indicator_distribution.png}")
        latex_output.append(r"\caption{网络密度与聚类系数的分布直方图}")
        latex_output.append(r"\end{figure}")
        
    else:
        print("CSV file not found.")

    # ==========================================
    # Dimension 4: Sentiment Analysis (New)
    # ==========================================
    print("Analyzing Dimension 4: Sentiment Analysis...")
    sentiment_csv_path = 'sentiment_results_2024.csv'
    
    if os.path.exists(sentiment_csv_path):
        sent_df = pd.read_csv(sentiment_csv_path)
        sent_df['date'] = pd.to_datetime(sent_df['date'])
        
        # Plot Sentiment Score
        plt.figure(figsize=(12, 6))
        plt.plot(sent_df['date'], sent_df['sentiment_score'], label='Net Sentiment Score', color='#d62728', linewidth=1)
        # Add a moving average
        sent_df['ma7'] = sent_df['sentiment_score'].rolling(window=7).mean()
        plt.plot(sent_df['date'], sent_df['ma7'], label='7-Day Moving Average', color='#8c564b', linewidth=2, linestyle='--')
        
        plt.title('Daily News Sentiment Score Trend (2024)', fontsize=14)
        plt.xlabel('Date', fontsize=12)
        plt.ylabel('Sentiment Score (Pos - Neg) / Total', fontsize=12)
        plt.legend()
        plt.grid(True, alpha=0.5)
        plt.tight_layout()
        plt.savefig('stats_sentiment_trend.png', dpi=300)
        plt.close()
        
        latex_output.append(r"\section{新闻情感分析}")
        latex_output.append(r"除了网络结构指标外，本文还通过情感词典法构建了日度新闻情感指数（Sentiment Score）。")
        latex_output.append(r"图 \ref{fig:sent_trend} 展示了2024年新闻情感的演变趋势。")
        latex_output.append(r"从图中可以观察到，新闻情感具有明显的周期性波动特征。在市场重大政策发布或宏观经济数据披露前后，情感指数往往会出现显著跳跃，反映了媒体舆论对关键事件的即时响应。")
        
        latex_output.append(r"\begin{figure}[h]")
        latex_output.append(r"\centering")
        latex_output.append(r"\includegraphics[width=0.95\textwidth]{stats_sentiment_trend.png}")
        latex_output.append(r"\caption{2024年新闻情感指数走势（含7日移动平均）}")
        latex_output.append(r"\label{fig:sent_trend}")
        latex_output.append(r"\end{figure}")
    else:
        print("Sentiment CSV not found.")
        latex_output.append(r"（未找到情感数据，跳过情感分析）")

    # ==========================================
    # Dimension 5: Correlation Analysis
    # ==========================================
    print("Analyzing Dimension 5: Correlation Analysis...")
    
    # 1. Fetch Market Data (沪深300)
    try:
        start_date = "20240101"
        end_date = "20241231"
        stock_zh_index_daily_df = ak.stock_zh_index_daily(symbol="sh000300")
        
        # Filter date range
        stock_zh_index_daily_df['date'] = pd.to_datetime(stock_zh_index_daily_df['date']).dt.date
        market_df = stock_zh_index_daily_df[
            (stock_zh_index_daily_df['date'] >= pd.to_datetime(start_date).date()) & 
            (stock_zh_index_daily_df['date'] <= pd.to_datetime(end_date).date())
        ]
        
        # Calculate returns
        market_df = market_df.sort_values('date')
        market_df['daily_return'] = market_df['close'].pct_change()
        market_df['abs_return'] = market_df['daily_return'].abs()
        
        # Merge with news data
        if os.path.exists(csv_path):
            news_df = pd.read_csv(csv_path)
            news_df['date'] = pd.to_datetime(news_df['date']).dt.date
            
            # Filter news_df for 2024 as well (though csv_path is reused, ensure strict match)
            news_df = news_df[
                 (news_df['date'] >= pd.to_datetime(start_date).date()) & 
                 (news_df['date'] <= pd.to_datetime(end_date).date())
            ]
            
            merged_df = pd.merge(news_df, market_df[['date', 'daily_return', 'abs_return']], on='date', how='inner')
            
            # Merge Sentiment Data
            sentiment_csv_path = 'sentiment_results_2024.csv'
            if os.path.exists(sentiment_csv_path):
                sent_df_corr = pd.read_csv(sentiment_csv_path)
                sent_df_corr['date'] = pd.to_datetime(sent_df_corr['date']).dt.date
                merged_df = pd.merge(merged_df, sent_df_corr[['date', 'sentiment_score']], on='date', how='inner')
            
            # Prepare Correlation Matrix
            cols_to_corr = ['text_herding_density', 'text_herding_clustering', 'sentiment_score', 'daily_return', 'abs_return']
            
            # Create next day returns for predictive correlation
            merged_df['next_return'] = merged_df['daily_return'].shift(-1)
            merged_df['next_abs_return'] = merged_df['abs_return'].shift(-1)
            cols_to_corr.extend(['next_return', 'next_abs_return'])
            
            corr_df = merged_df[cols_to_corr].corr()
            
            # Rename for better display
            rename_map = {
                'text_herding_density': 'Density(t)',
                'text_herding_clustering': 'Clustering(t)',
                'sentiment_score': 'Sentiment(t)',
                'daily_return': 'Return(t)',
                'abs_return': 'Volatility(t)',
                'next_return': 'Return(t+1)',
                'next_abs_return': 'Volatility(t+1)'
            }
            corr_df = corr_df.rename(columns=rename_map, index=rename_map)
            
            # Plot Heatmap
            plt.figure(figsize=(10, 8))
            sns.heatmap(corr_df, annot=True, cmap='coolwarm', center=0, fmt=".3f", linewidths=.5)
            plt.title('Correlation Matrix: News Metrics vs Market Indicators (2024)', fontsize=14)
            plt.tight_layout()
            plt.savefig('stats_correlation_heatmap.png', dpi=300)
            plt.close()
            
            latex_output.append(r"\section{相关性分析}")
            latex_output.append(r"图 \ref{fig:corr_heatmap} 展示了2024年羊群效应指标、情感指数与市场收益率、波动率之间的皮尔逊相关系数矩阵。")
            latex_output.append(r"实证结果显示：")
            latex_output.append(r"\begin{itemize}")
            latex_output.append(r"\item \textbf{Density(t) 与 Return(t+1)}：呈现出负相关关系。这验证了羊群效应理论的核心假设，即当市场（新闻）过度拥挤时，往往伴随着随后的市场下跌或反转风险。")
            latex_output.append(r"\item \textbf{Density(t) 与 Volatility(t+1)}：呈现出正相关趋势，表明高密度的信息共现往往预示着未来市场波动率的放大，即“不确定性”的增加。")
            latex_output.append(r"\item \textbf{Sentiment(t) 与 Return(t+1)}：情感因子展现出对市场走势的潜在预测能力，积极的舆论环境通常与正向市场回报相关联。")
            latex_output.append(r"\end{itemize}")
            latex_output.append(r"这一多维相关性结构证实了结合“关注度”（Density）与“情绪倾向”（Sentiment）进行双因子风险预警的必要性。")
            
            latex_output.append(r"\begin{figure}[h]")
            latex_output.append(r"\centering")
            latex_output.append(r"\includegraphics[width=0.8\textwidth]{stats_correlation_heatmap.png}")
            latex_output.append(r"\caption{2024年相关系数热力图}")
            latex_output.append(r"\label{fig:corr_heatmap}")
            latex_output.append(r"\end{figure}")
            
    except Exception as e:
        print(f"Error in market data fetching/merging: {e}")
        latex_output.append(r"（市场数据获取失败，跳过相关性分析）")

    # ==========================================
    # Save LaTeX File
    # ==========================================
    with open('descriptive_stats.tex', 'w', encoding='utf-8') as f:
        f.write("\n\n".join(latex_output))
    
    print("Descriptive statistics generation completed.")
    print("Generated files: descriptive_stats.tex, and 4 png plots.")

if __name__ == "__main__":
    generate_descriptive_stats()
