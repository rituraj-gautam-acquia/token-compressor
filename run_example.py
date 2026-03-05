from compressor import PromptCompressor

# --- CONFIGURATION ---
MODEL = "gpt-4o"
query = "What is the revenue growth for Alpha Corp?"
my_data = [
    "Alpha Corp revenue grew by 25% in Q3 2025 due to new software sales.",
    "The weather in Paris is quite lovely during the spring season.",
    "Financial reports show Alpha Corp growth is driven by expansion.",
    "The CEO of Alpha Corp announced a 15% dividend increase yesterday.",
    "To bake a cake, you need flour, sugar, eggs, and a lot of patience."
]
# ---------------------

def main():
    reducer = PromptCompressor(model_name=MODEL)
    
    # Calculate Original Stats
    original_text = "\n\n".join(my_data)
    original_tokens = reducer.estimate_tokens(original_text)
    original_cost = reducer.get_cost(original_text)
    
    # Calculate Compressed Stats
    compressed_text = reducer.compress(query, my_data, ratio=0.6)
    compressed_tokens = reducer.estimate_tokens(compressed_text)
    compressed_cost = reducer.get_cost(compressed_text)
    
    # CALCULATE SAVINGS
    tokens_saved = original_tokens - compressed_tokens
    cost_saved = original_cost - compressed_cost
    
    print(f"--- COST ANALYSIS ({MODEL}) ---")
    print(f"Original:   {original_tokens:>5} tokens | Cost: ${original_cost:.6f}")
    print(f"Compressed: {compressed_tokens:>5} tokens | Cost: ${compressed_cost:.6f}")
    print(f"--------------------------------------------------")
    print(f"💰 COST SAVED: ${cost_saved:.6f} per request")
    print(f"📉 TOKEN REDUCTION: {((1 - compressed_tokens/original_tokens)*100):.1f}%")
    print(f"--------------------------------------------------")
    print(f"\nCOMPRESSED CONTEXT:\n{compressed_text}")
    print("-" * 20)
    print(f"\nORIGINAL CONTEXT:\n{original_text}")
    #print(original_text)

if __name__ == "__main__":
    main()