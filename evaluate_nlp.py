import pandas as pd
from nlp_processor import NLPProcessor
import random

def calculate_precision_at_k(df, processor, k=5, num_queries=20):
    processor.build_index(df['text'].tolist(), df.to_dict('records'))
    
    # Ground truth categories
    categories = df['category'].unique()
    
    total_precision = 0
    
    print(f"Running evaluation on {num_queries} random queries...")
    
    for _ in range(num_queries):
        # Pick a random ticket as a "query" and try to find others of the same category
        target_row = df.sample(1).iloc[0]
        target_category = target_row['category']
        
        # Simulate a search query based on the text (or just use the text itself)
        query_text = target_row['text']
        
        results = processor.search(query_text, top_k=k+1) # +1 because the query itself will be found
        
        # Filter out the query item itself if it appears (it usually does at rank 1)
        # We want to see if the OTHER results are relevant
        relevant_count = 0
        valid_results = [r for r in results if r['text'] != query_text][:k]
        
        if not valid_results:
             continue

        for r in valid_results:
            if r['metadata']['category'] == target_category:
                relevant_count += 1
                
        precision = relevant_count / len(valid_results)
        total_precision += precision
        
    avg_precision = total_precision / num_queries
    print(f"Average Precision@{k}: {avg_precision:.4f}")
    return avg_precision

if __name__ == "__main__":
    df = pd.read_csv("customer_support_tickets.csv")
    proc = NLPProcessor()  # Will load sentence transformer
    p_at_5 = calculate_precision_at_k(df, proc, k=5)
