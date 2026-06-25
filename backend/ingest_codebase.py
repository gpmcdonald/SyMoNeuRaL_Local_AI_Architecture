import os
import requests
import chromadb
import uuid
import time

OLLAMA_EMBED_URL = "http://localhost:11434/api/embeddings"
EMBED_MODEL = "nomic-embed-text"
TARGET_DIRECTORY = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'meta-symoneural'))

VALID_EXTENSIONS = {".bb", ".bbappend", ".conf", ".inc", ".c", ".cpp", ".h", ".py", ".sh", ".txt", ".md", ".json", ".html", ".css", ".js"}
CHUNK_SIZE = 1200
CHUNK_OVERLAP = 200

print("[*] Connecting to ChromaDB instance...")
DB_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'local_memory_db'))
chroma_client = chromadb.PersistentClient(path=DB_PATH)
code_collection = chroma_client.get_or_create_collection(name="symoneural_codebase")

def get_embedding(text):
    try:
        response = requests.post(OLLAMA_EMBED_URL, json={"model": EMBED_MODEL, "prompt": text})
        return response.json().get("embedding", [])
    except Exception as e:
        print(f"[!] Embedding Generation Failure: {e}")
        return []

def chunk_text(text, chunk_size, overlap):
    chunks, start, text_length = [], 0, len(text)
    while start < text_length:
        end = start + chunk_size
        chunks.append(text[start:end])
        start += (chunk_size - overlap)
    return chunks

def process_file(filepath):
    filename = os.path.basename(filepath)
    try:
        with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
            content = f.read()
    except Exception:
        return

    if not content.strip(): return
    chunks = chunk_text(content, CHUNK_SIZE, CHUNK_OVERLAP)
    print(f"[INDEXING] File: '{filename}' into {len(chunks)} shards.")

    for i, chunk in enumerate(chunks):
        contextualized_chunk = f"File Path: {filepath}\n\nContents:\n{chunk}"
        embedding = get_embedding(contextualized_chunk)
        if not embedding: continue

        code_collection.add(
            ids=[f"{filepath}_chunk_{i}_{str(uuid.uuid4())[:8]}"],
            embeddings=[embedding],
            documents=[contextualized_chunk],
            metadatas=[{"filename": filename, "filepath": filepath, "type": "source_code"}]
        )
        time.sleep(0.02)

if __name__ == "__main__":
    print("=== Starting Project Vectorization Ingestion Engine ===")
    if not os.path.exists(TARGET_DIRECTORY):
        print(f"[!] Target directory not found: {TARGET_DIRECTORY}")
        exit(1)

    for root, dirs, files in os.walk(TARGET_DIRECTORY):
        dirs[:] = [d for d in dirs if not d.startswith('.') and d != 'local_memory_db']
        for file in files:
            if os.path.splitext(file)[1].lower() in VALID_EXTENSIONS:
                process_file(os.path.join(root, file))
    print(f"=== Process Complete. Vector Count: {code_collection.count()} ===")
