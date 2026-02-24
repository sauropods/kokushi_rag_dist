import http.server
import socketserver
import json
import os
import sys
from pathlib import Path
import math
import re
from google import genai
from google.genai import types
from dotenv import load_dotenv

# --- RAG Logic ---
DB_PATH = Path(__file__).parent / "vector_store_gemini.json"
GEMINI_EMBEDDING_MODEL = "models/text-embedding-004"
GEMINI_MODEL_NAME = "gemini-2.0-flash"

# Load env
load_dotenv()
api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
client = genai.Client(api_key=api_key)

def format_kokushi_source(filename, number):
    year_match = re.search(r"tp(\d{2})", filename)
    block_match = re.search(r"-01([a-z])", filename)
    if year_match and block_match:
        year = 94 + int(year_match.group(1))
        block = block_match.group(1).upper()
        return f"{year}{block}{number}"
    return f"{filename} (No.{number})"

# Cache the vector store in memory
VECTOR_STORE_CACHE = None

def load_vector_store():
    global VECTOR_STORE_CACHE
    if VECTOR_STORE_CACHE:
        return VECTOR_STORE_CACHE
    
    if not DB_PATH.exists():
        print(f"Error: Database not found at {DB_PATH}")
        return []
        
    print(f"Loading DB from {DB_PATH}...")
    with open(DB_PATH, "r", encoding="utf-8") as f:
        VECTOR_STORE_CACHE = json.load(f)
    print(f"Loaded {len(VECTOR_STORE_CACHE)} docs.")
    return VECTOR_STORE_CACHE

def cosine_similarity(v1, v2):
    dot = sum(a * b for a, b in zip(v1, v2))
    n1 = math.sqrt(sum(a * a for a in v1))
    n2 = math.sqrt(sum(b * b for b in v2))
    return dot / (n1 * n2) if n1 > 0 and n2 > 0 else 0.0

def run_rag(question):
    yield "_(Thinking process started..._)\n\n"
    
    # 1. Load DB
    yield "_Loading database..._ "
    vector_store = load_vector_store()
    if not vector_store:
        yield "\n**Error: Database not loaded.**"
        return
    yield "✅\n"

    # 2. Embed
    yield "_Analyzing question..._ "
    try:
        result = client.models.embed_content(
            model=GEMINI_EMBEDDING_MODEL,
            contents=question,
            config=types.EmbedContentConfig(task_type="RETRIEVAL_QUERY")
        )
        q_emb = result.embeddings[0].values
        yield "✅\n"
    except Exception as e:
        yield f"\n**Error embedding:** {e}"
        return

    # 3. Retrieve
    yield "_Searching documents..._ "
    scored = []
    for doc in vector_store:
        s = cosine_similarity(q_emb, doc["embedding"])
        scored.append((s, doc))
    scored.sort(key=lambda x: x[0], reverse=True)
    
    top_docs = scored[:5]
    yield f"✅ (Found {len(top_docs)} sources)\n\n"
    
    context = ""
    for s, doc in top_docs:
        source_id = format_kokushi_source(doc['metadata'].get('source', ''), doc['metadata'].get('number', ''))
        context += f"---\n[Similarity: {s:.3f}] Source: {source_id}\n{doc['text']}\n"

    # 4. Generate
    yield "**Answer**:\n"
    
    prompt = f"""あなたは医師国家試験の過去問分析AIです。
ユーザーは「試験の傾向」や「問われるポイント」を知りたがっています。

以下の【参考情報（過去問の抜粋）】を分析し、共通して問われているテーマ、知識、判断基準などの「傾向」を要約して回答してください。
個別の問題の正答を答えるのではなく、メタ的な視点で「どのようなことが問われやすいか」を解説してください。

【参考情報】:
{context}

ユーザーの質問:
{question}

傾向分析結果:"""

    try:
        response = client.models.generate_content_stream(
            model=GEMINI_MODEL_NAME,
            contents=prompt
        )
        for chunk in response:
            if chunk.text:
                yield chunk.text
    except Exception as e:
        yield f"\n**Error generating:** {e}"

# --- HTTP Server ---
class RagRequestHandler(http.server.SimpleHTTPRequestHandler):
    protocol_version = "HTTP/1.1"  # REQUIRED for Chunked Transfer Encoding

    def do_GET(self):
        if self.path == "/" or self.path == "/index.html":
            self.path = "/rag_ui.html" # Serve our UI by default
        return super().do_GET()

    def do_POST(self):
        if self.path == "/api/query":
            content_length = int(self.headers['Content-Length'])
            body = self.rfile.read(content_length).decode('utf-8')
            try:
                data = json.loads(body)
                query = data.get("query", "")
                
                self.send_response(200)
                self.send_header('Content-Type', 'text/plain; charset=utf-8')
                self.send_header('Transfer-Encoding', 'chunked')
                self.end_headers()
                
                # Streaming Response
                for text_chunk in run_rag(query):
                    # Write chunk length (hex) + CRLF + data + CRLF
                    chunk_bytes = text_chunk.encode('utf-8')
                    self.wfile.write(f"{len(chunk_bytes):X}\r\n".encode('utf-8'))
                    self.wfile.write(chunk_bytes)
                    self.wfile.write(b"\r\n")
                    self.wfile.flush()
                
                # End chunked stream (0 length)
                self.wfile.write(b"0\r\n\r\n")
                
            except Exception as e:
                print(f"Error handling request: {e}")
        else:
            self.send_error(404)

PORT = 8000

if __name__ == "__main__":
    print(f"Starting Fast RAG Server on http://localhost:{PORT}")
    with socketserver.TCPServer(("", PORT), RagRequestHandler) as httpd:
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            pass
