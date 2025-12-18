import akshare as ak
import unicodedata
import re

def normalize_name(name):
    name = unicodedata.normalize('NFKC', name)
    name = re.sub(r'\s+', '', name)
    return name

def fetch_csi300_akshare():
    print("Fetching CSI 300 constituents via akshare (CSINDEX source)...")
    try:
        # Try getting from CSINDEX (most reliable)
        df = ak.index_stock_cons_csindex(symbol="000300")
        
        if df is not None and not df.empty:
            print(f"Fetched {len(df)} companies.")
            print(df.head())
            print("Columns:", df.columns)
            
            # CSINDEX usually returns '成份券代码', '成份券名称', etc.
            name_col = None
            # Prioritize specific column names
            possible_names = ['成分券名称', '成份券名称', '品种名称', '证券简称', 'stock_name', 'name']
            for target in possible_names:
                if target in df.columns:
                    name_col = target
                    break
            
            if not name_col:
                # Fallback search but exclude '指数' (Index)
                for col in df.columns:
                    if ('名称' in col or 'name' in col.lower()) and '指数' not in col and 'index' not in col.lower():
                        name_col = col
                        break
            
            print(f"Selected name column: {name_col}")
            
            if name_col:
                companies = df[name_col].tolist()
                normalized_companies = [normalize_name(str(c)) for c in companies]
                
                # Deduplicate and sort
                unique_companies = sorted(list(set(normalized_companies)))
                
                print(f"Total unique companies: {len(unique_companies)}")
                
                with open('company_list.txt', 'w', encoding='utf-8') as f:
                    for c in unique_companies:
                        f.write(c + '\n')
                print("Saved to company_list.txt")
            else:
                print("Could not find name column.")
        else:
            print("Empty result from CSINDEX.")
            
    except Exception as e:
        print(f"Error with CSINDEX: {e}")
        # Fallback to Sina
        try:
            print("Trying alternative: index_stock_cons_sina...")
            df = ak.index_stock_cons_sina(symbol="000300")
            # ... process similar to above ...
            if df is not None and not df.empty:
                print(f"Fetched {len(df)} companies from Sina.")
                # Sina usually returns 'code', 'name'
                if 'name' in df.columns:
                     companies = df['name'].tolist()
                     companies = [normalize_name(str(c)) for c in companies]
                     companies = sorted(list(set(companies)))
                     with open('company_list.txt', 'w', encoding='utf-8') as f:
                        for c in companies:
                            f.write(c + '\n')
                     print("Saved to company_list.txt")
        except Exception as e2:
            print(f"Error with Sina: {e2}")

if __name__ == "__main__":
    fetch_csi300_akshare()
