import re
import os
import nltk
from rank_bm25 import BM25Okapi
from nltk.corpus import stopwords

class PromptCompressor:
    # UPDATED MARCH 2026 PRICING (USD per 1,000,000 Input Tokens)
    PRICING = {
        "gpt-5": 1.25,
        "gpt-4o": 2.50,
        "claude-3-5-sonnet": 3.00,
        "gemini-3-pro": 2.00,
        "gemini-3-1-flash": 0.25,  # Latest low-cost leader
        "gemini-1-5-flash": 0.075
    }

    def __init__(self, model_name="gpt-4o"):
        self.model_name = model_name
        # Venv-aware NLTK setup
        venv_path = os.environ.get('VIRTUAL_ENV')
        if venv_path:
            nltk_path = os.path.join(venv_path, 'nltk_data')
            os.makedirs(nltk_path, exist_ok=True)
            nltk.data.path.append(nltk_path)
            nltk.download('stopwords', download_dir=nltk_path, quiet=True)
        else:
            nltk.download('stopwords', quiet=True)
            
        self.stop_words = set(stopwords.words('english'))

    def estimate_tokens(self, text):
        #"""Estimation: 1 token ≈ 4 characters for English."""
        #if not text: return 0
        #return max(1, len(text) // 4)
        """
        Updated Estimation: Technical Text standard.
        Formula: (Word Count / 0.75) 
        This is typically more accurate for LLM prompts than character counts.
        """
        if not text: return 0
        words = text.split()
        return max(1, int(len(words) / 0.75))

    def get_cost(self, text):
        """Returns the cost in USD for a given text."""
        tokens = self.estimate_tokens(text)
        price_per_m = self.PRICING.get(self.model_name, 2.50)
        return (tokens / 1_000_000) * price_per_m

    def compress(self, query, chunks, ratio=0.75):
        if not chunks: return ""
        tokenized_query = re.findall(r'\w+', query.lower())
        tokenized_corpus = [re.findall(r'\w+', c.lower()) for c in chunks]
        
        bm25 = BM25Okapi(tokenized_corpus)
        scores = bm25.get_scores(tokenized_query)
        ranked = sorted(zip(chunks, scores), key=lambda x: x[1], reverse=True)
        
        keep_count = max(1, int(len(ranked) * ratio))
        top_chunks = [item[0] for item in ranked[:keep_count]]

        cleaned = []
        for text in top_chunks:
            text = " ".join(text.split())
            words = [w for w in text.split() if w.lower() not in self.stop_words]
            cleaned.append(" ".join(words))

        return "\n\n".join(cleaned)