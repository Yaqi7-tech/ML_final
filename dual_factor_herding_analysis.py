import os
# import requests
# import time
import pandas as pd
import numpy as np
import networkx as nx
import itertools
import jieba
import jieba.posseg as pseg
import matplotlib.pyplot as plt
import matplotlib
from io import StringIO
from pdfminer.pdfinterp import PDFResourceManager, PDFPageInterpreter
from pdfminer.pdfpage import PDFPage
from pdfminer.converter import TextConverter
from pdfminer.layout import LAParams
from datetime import datetime, timedelta

# Configure Chinese font
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# --- Configuration ---
START_DATE = '2024-01-01'
END_DATE = '2024-12-31'
DATA_DIR = 'rmrb_data'
COMPANY_LIST_FILE = 'company_list.txt'
POS_DICT_FILE = '正面情感词语（中文）.csv'
NEG_DICT_FILE = '负面情感词语（中文）.csv'
OUTPUT_FILE = 'dual_factor_herding_results.csv'

# Ensure data directory exists
if not os.path.exists(DATA_DIR):
    os.makedirs(DATA_DIR)

# --- 1. Data Loading & Preprocessing Helpers ---

def load_sentiment_dict(file_path):
    """Load sentiment dictionary from CSV file (GBK encoded)."""
    words = set()
    if os.path.exists(file_path):
        try:
            with open(file_path, 'r', encoding='gbk', errors='ignore') as f:
                for line in f:
                    word = line.strip().strip('"').strip()
                    if word:
                        words.add(word)
            print(f"Loaded {len(words)} words from {file_path}")
        except Exception as e:
            print(f"Error loading {file_path}: {e}")
    else:
        print(f"Warning: File not found: {file_path}")
    return words

def load_whitelist(file_path):
    """Load company whitelist for NER."""
    whitelist = set()
    if os.path.exists(file_path):
        with open(file_path, 'r', encoding='utf-8') as f:
            for line in f:
                name = line.strip()
                if name:
                    whitelist.add(name)
                    jieba.add_word(name)
        print(f"Loaded {len(whitelist)} companies into whitelist.")
    else:
        print(f"Warning: {file_path} not found. Whitelist filtering disabled.")
    return whitelist

def download_pdf(date_str, pages_per_day=4):
    """Download PDFs for a specific date (optional step)."""
    year = date_str[:4]
    month = date_str[5:7]
    day = date_str[8:10]
    date_dir = os.path.join(DATA_DIR, date_str)
    
    if not os.path.exists(date_dir):
        os.makedirs(date_dir)
        
    headers = {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/95.0.4638.69 Safari/537.36'
    }
    
    downloaded_files = []
    # print(f"Checking news for {date_str}...")
    for page in range(1, pages_per_day + 1):
        filename = f'{page:02}.pdf'
        filepath = os.path.join(date_dir, filename)
        
        if os.path.exists(filepath):
            downloaded_files.append(filepath)
            continue
            
        # Download logic skipped for speed if we assume data exists, 
        # but kept here if needed. Uncomment to enable downloading.
        # url = f'http://paper.people.com.cn/rmrb/images/{year}-{month}/{day}/{page:02}/rmrb{year}{month}{day}{page:02}.pdf'
        # ... (download code omitted for brevity in this refactor, assuming local data)
        
    return downloaded_files

def extract_text_from_pdf(file_path):
    """Extract text from PDF using pdfminer."""
    output = StringIO()
    manager = PDFResourceManager()
    converter = TextConverter(manager, output, laparams=LAParams())
    interpreter = PDFPageInterpreter(manager, converter)
    
    text = ""
    try:
        with open(file_path, 'rb') as infile:
            for page in PDFPage.get_pages(infile, check_extractable=True):
                interpreter.process_page(page)
        text = output.getvalue()
        text = text.replace('\n', '').replace(' ', '')
    except Exception as e:
        # print(f"Error parsing {file_path}: {e}")
        pass
    finally:
        converter.close()
        output.close()
    return text

# --- 2. Core Logic: Dual-Factor Analysis ---

def analyze_network_factor(entities_list):
    """
    Factor 1: Network Structure (Density, Clustering)
    Input: List of entity lists (one list per article/page)
    """
    G = nx.Graph()
    for entities in entities_list:
        if len(entities) > 1:
            pairs = list(itertools.combinations(entities, 2))
            for p1, p2 in pairs:
                if G.has_edge(p1, p2):
                    G[p1][p2]['weight'] += 1
                else:
                    G.add_edge(p1, p2, weight=1)
    
    if len(G.nodes) < 2:
        return 0.0, 0.0, G
        
    density = nx.density(G)
    avg_clustering = nx.average_clustering(G)
    return density, avg_clustering, G

def analyze_sentiment_factor(text, pos_words, neg_words):
    """
    Factor 2: Sentiment Direction (Score, Polarity)
    Input: Full text string of the day
    """
    words = jieba.lcut(text)
    total_words = len(words)
    
    pos_count = 0
    neg_count = 0
    
    for word in words:
        if word in pos_words:
            pos_count += 1
        elif word in neg_words:
            neg_count += 1
            
    # Metric 1: Sentiment Score (Net Density)
    # Reflects the "intensity" of net sentiment relative to total information
    sentiment_score = 0
    if total_words > 0:
        sentiment_score = (pos_count - neg_count) / total_words
        
    # Metric 2: Sentiment Polarity
    # Reflects the "direction" (-1 to 1) ignoring neutral noise
    sentiment_polarity = 0
    total_sent_words = pos_count + neg_count
    if total_sent_words > 0:
        sentiment_polarity = (pos_count - neg_count) / total_sent_words
        
    return sentiment_score, sentiment_polarity, pos_count, neg_count, total_words

def extract_entities(text, whitelist):
    """Extract entities based on whitelist."""
    words = jieba.cut(text)
    entities = []
    for word in words:
        if word in whitelist:
            entities.append(word)
    return list(set(entities))

# --- 3. Main Processing Loop ---

def main():
    print("Starting Dual-Factor Herding Analysis...")
    
    # Init Resources
    whitelist = load_whitelist(COMPANY_LIST_FILE)
    pos_words = load_sentiment_dict(POS_DICT_FILE)
    neg_words = load_sentiment_dict(NEG_DICT_FILE)
    
    # Date Range
    start = datetime.strptime(START_DATE, '%Y-%m-%d')
    end = datetime.strptime(END_DATE, '%Y-%m-%d')
    date_list = [(start + timedelta(days=x)).strftime('%Y-%m-%d') for x in range((end - start).days + 1)]
    
    results = []
    
    # Process Each Day
    for date_str in date_list:
        print(f"Processing {date_str}...", end='\r')
        
        # 1. Get Data
        pdf_files = download_pdf(date_str)
        if not pdf_files:
            results.append({'date': date_str, 'density': 0, 'clustering': 0, 'sentiment_score': 0, 'sentiment_polarity': 0})
            continue
            
        daily_full_text = ""
        daily_entities_list = []
        
        # 2. Extract Content
        for pdf_file in pdf_files:
            text = extract_text_from_pdf(pdf_file)
            if text:
                daily_full_text += text
                entities = extract_entities(text, whitelist)
                if entities:
                    daily_entities_list.append(entities)
        
        # 3. Factor 1: Network Analysis
        density, clustering, _ = analyze_network_factor(daily_entities_list)
        
        # 4. Factor 2: Sentiment Analysis
        sent_score, sent_polarity, _, _, _ = analyze_sentiment_factor(daily_full_text, pos_words, neg_words)
        
        results.append({
            'date': date_str,
            'density': density,
            'clustering': clustering,
            'sentiment_score': sent_score,
            'sentiment_polarity': sent_polarity
        })
        
    print("\nProcessing complete.")
    
    # --- 4. Post-Processing & Quadrant Classification ---
    
    df = pd.DataFrame(results)
    
    # Handle missing values
    df = df.fillna(0)
    
    # Calculate Thresholds (Median)
    density_med = df['density'].median()
    sentiment_med = df['sentiment_score'].median() # Use score or polarity? Score is density-like, fits better with Density.
    
    print(f"Density Median: {density_med:.4f}")
    print(f"Sentiment Median: {sentiment_med:.4f}")
    
    # Classification
    def classify_regime(row):
        is_high_density = row['density'] > density_med
        is_high_sentiment = row['sentiment_score'] > sentiment_med
        
        if is_high_density and is_high_sentiment:
            return "Euphoria (High Dens + High Sent)"
        elif is_high_density and not is_high_sentiment:
            return "Panic/Policy (High Dens + Low Sent)"
        elif not is_high_density and is_high_sentiment:
            return "Quiet Optimism (Low Dens + High Sent)"
        else:
            return "Quiet Pessimism (Low Dens + Low Sent)"
            
    df['regime'] = df.apply(classify_regime, axis=1)
    
    # Save Results
    df.to_csv(OUTPUT_FILE, index=False)
    print(f"Dual-factor results saved to {OUTPUT_FILE}")
    
    # --- 5. Visualization (Dual-Factor Plot) ---
    plt.figure(figsize=(14, 8))
    
    # Scatter Plot of Days
    colors = {'Euphoria (High Dens + High Sent)': 'red', 
              'Panic/Policy (High Dens + Low Sent)': 'green', 
              'Quiet Optimism (Low Dens + High Sent)': 'orange', 
              'Quiet Pessimism (Low Dens + Low Sent)': 'gray'}
    
    for regime, color in colors.items():
        subset = df[df['regime'] == regime]
        plt.scatter(subset['density'], subset['sentiment_score'], label=regime, alpha=0.6, s=30, c=color)
        
    plt.axvline(x=density_med, color='black', linestyle='--', alpha=0.5, label='Density Median')
    plt.axhline(y=sentiment_med, color='black', linestyle='--', alpha=0.5, label='Sentiment Median')
    
    plt.title('Textual Herding Dual-Factor Quadrants (2024)')
    plt.xlabel('Network Density (Attention Intensity)')
    plt.ylabel('Sentiment Score (Emotional Direction)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.savefig('dual_factor_quadrants.png', dpi=300)
    print("Quadrant plot saved to dual_factor_quadrants.png")

if __name__ == "__main__":
    main()
