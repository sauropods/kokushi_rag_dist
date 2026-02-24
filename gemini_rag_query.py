import os
import sys
import json
import math

import re
from pathlib import Path
from google import genai
from google.genai import types
from dotenv import load_dotenv

# configuration
DB_PATH = Path(__file__).parent / "vector_store_gemini.json"
GEMINI_EMBEDDING_MODEL = "models/text-embedding-004"
GEMINI_MODEL_NAME = "gemini-2.0-flash"

# Load environment variables (API Key)
load_dotenv()
api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")

if not api_key:
    print("Error: API Key not found in .env. Please set GOOGLE_API_KEY or GEMINI_API_KEY.")
    sys.exit(1)

# Initialize Client
client = genai.Client(api_key=api_key)

def format_kokushi_source(filename, number):
    year_match = re.search(r"tp(\d{2})", filename)
    block_match = re.search(r"-01([a-z])", filename)
    if year_match and block_match:
        year = 94 + int(year_match.group(1))
        block = block_match.group(1).upper()
        return f"{year}{block}{number}"
    return f"{filename} (No.{number})"

def cosine_similarity(v1, v2):
    dot_product = sum(a * b for a, b in zip(v1, v2))
    norm_v1 = math.sqrt(sum(a * a for a in v1))
    norm_v2 = math.sqrt(sum(b * b for b in v2))
    return dot_product / (norm_v1 * norm_v2) if norm_v1 > 0 and norm_v2 > 0 else 0.0

def query_gemini_rag(question):
    if not DB_PATH.exists():
        print(f"Error: Database not found at {DB_PATH}.")
        return

    print(f"Loading Vector Store (Gemini Embeddings)...")
    with open(DB_PATH, "r", encoding="utf-8") as f:
        vector_store = json.load(f)
    print(f"Loaded {len(vector_store)} documents.")
    
    # 1. Embed question using Gemini API
    print(f"Embedding question using Gemini API ({GEMINI_EMBEDDING_MODEL})...")
    try:
        result = client.models.embed_content(
            model=GEMINI_EMBEDDING_MODEL,
            contents=question,
            config=types.EmbedContentConfig(task_type="RETRIEVAL_QUERY")
        )
        q_embedding = result.embeddings[0].values
    except Exception as e:
        print(f"Error embedding via API: {e}")
        return

    # 2. Local Retrieval
    print("Retrieving best contexts locally...")
    scored_docs = []
    for doc in vector_store:
        score = cosine_similarity(q_embedding, doc["embedding"])
        scored_docs.append((score, doc))
    
    scored_docs.sort(key=lambda x: x[0], reverse=True)
    
    # Gemini can handle much larger context
    top_k = 15
    top_docs = scored_docs[:top_k]
    
    context_text = ""
    for score, doc in top_docs:
        source_id = format_kokushi_source(doc['metadata'].get('source', ''), doc['metadata'].get('number', ''))
        context_text += f"---\n[Similarity: {score:.4f}] 出典: {source_id}\n"
        context_text += f"{doc['text']}\n"
    
    # 3. Generation using Gemini
    print(f"Analyzing trends using Gemini ({GEMINI_MODEL_NAME})...\n")
    
    prompt = f"""あなたは日本の医師国家試験の過去問分析に精通した専門家です。
以下の過去問情報を参考にして、ユーザーの質問に対する「傾向分析」を詳しく行ってください。

【指示】
1. 個別の問題の正解を教えるだけでなく、複数の問題に共通する「問われやすい知識」や「ひっかけ의 패턴」を抽出してください。
2. 臨床的な重要性や、最新のガイドラインに基づいた視点があれば補足してください。
3. 可能な限り、出典（ファイル名や番号）を明記して説明してください。

【参考にする過去問情報】
{context_text}

【ユーザーの質問】
{question}

回答:"""

    try:
        # Stream the response
        response = client.models.generate_content_stream(
            model=GEMINI_MODEL_NAME,
            contents=prompt
        )
        
        print("--- Gemini Analysis Results ---")
        for chunk in response:
            if chunk.text:
                print(chunk.text, end="", flush=True)
        print("\n\n--- End of Analysis ---")
        
    except Exception as e:
        print(f"Error during Gemini generation: {e}")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python gemini_rag_query.py \"your query\"")
        sys.exit(1)
        
    user_query = sys.argv[1]
    query_gemini_rag(user_query)
