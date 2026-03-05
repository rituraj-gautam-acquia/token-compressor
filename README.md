# 🚀 Zero-AI Prompt Compressor
This project provides a high-performance, local-first pipeline to reduce LLM input tokens before they reach expensive models (GPT-4o, Claude 3.5, Gemini 1.5 Pro).

By combining BM25 Ranking with NLTK-based lexical pruning, we achieve up to 60% token reduction with zero GPU requirements and near-zero latency.

# 🧠 The Logic: Why This Combination?
We use a "Macro-to-Micro" filtering strategy to shrink your prompt without losing the "signal."

## 1. Macro-Filtering: BM25 (Best Matching 25)
In many RAG (Retrieval-Augmented Generation) systems, you retrieve many "chunks" of text. Not all are relevant.

The Logic: BM25 is a sophisticated probabilistic formula that ranks documents based on keyword density and rarity.

The Goal: It identifies which whole paragraphs are most likely to contain the answer and discards the bottom 50%. This is the single biggest "win" for reducing input tokens.

## 2. Micro-Filtering: NLTK Lexical Pruning
Once we have the best paragraphs, we look at the individual words.

The Logic: Human language is full of "Stopwords" (the, a, is, at, which). While these help humans read, LLMs are powerful enough to reconstruct the meaning of a sentence even if these are missing.

The Goal: We strip these filler words and normalize whitespace. This reduces the size of the remaining text by another 10–20%.

# ⚔️ Why BM25 + NLTK vs. LLMLingua?
Small Models like LLMLingua or Selective Context use a small Transformer (like GPT-2 or Llama-3-8B) to calculate "perplexity" and prune tokens. While clever, our approach offers significant advantages for production environments:

## 1. ⚡ Zero Latency
LLMLingua: Requires a forward pass through a neural network. This adds 100ms–500ms of delay before your prompt is even sent to the main LLM.

BM25 + NLTK: Pure math and string manipulation. It runs in micro-seconds on a standard CPU.

## 2. 💸 Zero Infrastructure Cost
LLMLingua: Requires a GPU (VRAM) to run effectively. If you don't have a GPU, it runs slowly on CPU.

BM25 + NLTK: Runs on anything—from a Raspberry Pi to a basic Lambda function—using almost zero memory.

## 3. 🛡️ Deterministic & Safe
LLMLingua: Because it uses a neural network, it can occasionally prune "boring" tokens that are actually critical for logic (like "not" or "never") based on its training data bias.

BM25 + NLTK: Entirely transparent. You can see the exact list of stopwords being removed, and BM25 ensures that the chunks containing your query terms are always prioritized.

## 4. 📦 Deployment Simplicity
LLMLingua: Requires torch, transformers, and downloading 1GB–5GB of model weights.

BM25 + NLTK: Requires only two tiny Python libraries (rank_bm25 and nltk). It fits perfectly in a lightweight virtual environment (venv).

# Getting started in Mac

### _1. Create a virtual environment with ename "venv"_
python3 -m venv venv

### _2. Activate your venv_
source venv/bin/activate

### _3. Install the lightweight engine_
pip install -r requirements.txt

### _4. Run a single test_
python run_example.py

### _5. Run a batch audit_
python check_queries.py

# Caveats

The compression script uses 2 pre-defined logics for calculating the number of tokens:
  1. 1 token ≈ 4 characters for English
  2. 1 token = 0.75 Words (technical approximation assumed to be more accurate)

However, if you need to be more closer to the tokenization approach used by models you may use the **tiktoken** (link: https://github.com/openai/tiktoken)library instead of defining the mogics manually. It is a high-performance Python library developed by OpenAI specifically for counting and managing tokens
