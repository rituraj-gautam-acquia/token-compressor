from compressor import PromptCompressor

# --- BATCH CONFIGURATION ---
MODEL = "gpt-5"
RATIO = 0.5  # Throw away 50% of the input chunks

# These are the questions your users are asking
queries = [
    "What is the revenue for Alpha Corp?",
    "Who is the CEO?",
    "Tell me about engineering bugs."
]

# This is your massive "Knowledge Base" (Input Context)
# In a real app, this could be 50+ paragraphs.
knowledge_base = [
    "Alpha Corp's total revenue reached $50M in the fiscal year 2025.",
    "The weather in London is usually rainy during the winter months.",
    "CEO Jane Doe is leading the strategic pivot towards AI and Robotics.",
    "The marketing signups for the 'Alpha' campaign hit 5,000 users.",
    "Engineering reported several high-priority bugs in the core engine.",
    "To bake a chocolate cake, you need cocoa, flour, and 3 large eggs.",
    "Alpha Corp's growth is driven by international expansion in Asia."
]
# ---------------------------

def run_input_audit():
    reducer = PromptCompressor(model_name=MODEL)
    total_input_saved_usd = 0
    
    print(f"--- INPUT TOKEN AUDIT: {MODEL} ---")
    
    for i, q in enumerate(queries, 1):
        # 1. Calculate 'Full' Input (Prompt + All Chunks)
        full_input_text = f"Question: {q}\nContext: " + "\n".join(knowledge_base)
        full_tokens = reducer.estimate_tokens(full_input_text)
        full_cost = reducer.get_cost(full_input_text)
        
        # 2. Calculate 'Reduced' Input (Prompt + Filtered Chunks)
        reduced_context = reducer.compress(q, knowledge_base, ratio=RATIO)
        reduced_input_text = f"Question: {q}\nContext: " + reduced_context
        red_tokens = reducer.estimate_tokens(reduced_input_text)
        red_cost = reducer.get_cost(reduced_input_text)
        
        # 3. Savings Math
        savings = full_cost - red_cost
        total_input_saved_usd += savings
        
        print(f"\nQUERY {i}: '{q}'")
        print(f"  Full Input Tokens:    {full_tokens}")
        print(f"  Reduced Input Tokens: {red_tokens}")
        print(f"  Input Tokens Saved:   {full_tokens - red_tokens}")
        print(f"  💰 Input Money Saved: ${savings:.6f}")

    print("\n" + "="*40)
    print(f"   TOTAL BATCH INPUT SAVINGS")
    print("="*40)
    print(f"Total Money Saved: ${total_input_saved_usd:.6f}")
    print(f"Projected Monthly Savings (10k/day): ${(total_input_saved_usd/len(queries)) * 10000 * 30:,.2f}")
    print("="*40)

if __name__ == "__main__":
    run_input_audit()