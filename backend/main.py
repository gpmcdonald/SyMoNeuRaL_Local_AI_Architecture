import os
import json
import requests
import psycopg2
import chromadb
import sys
from contextlib import asynccontextmanager
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from celery.result import AsyncResult
from backend.celery_worker import celery_app
from dotenv import load_dotenv

# Initialize system environment keys safely
load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '.env'))

# Ensure Python can natively resolve the local model builder libraries
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GGUF_PY_DIR = os.path.join(ROOT_DIR, "src", "model_builder", "gguf-py")
if GGUF_PY_DIR not in sys.path:
    sys.path.append(GGUF_PY_DIR)

def get_db_connection():
    return psycopg2.connect(
        host="localhost",
        database="symoneural_apps",
        user="google",
        password=os.getenv("DB_PASSWORD")
    )

@asynccontextmanager
async def lifespan(app: FastAPI):
    conn = get_db_connection()
    cur = conn.cursor()
    cur.execute("CREATE TABLE IF NOT EXISTS ravencalc_logs (id SERIAL PRIMARY KEY, expression TEXT, result TEXT, timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP);")
    conn.commit()
    cur.close()
    conn.close()
    yield

app = FastAPI(title="SyMoNeuRaL Unified API Hub", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=True, allow_methods=["*"], allow_headers=["*"])

OLLAMA_URL = "http://localhost:11434/api/generate"
OLLAMA_EMBED_URL = "http://localhost:11434/api/embeddings"
DB_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'local_memory_db'))
chroma_client = chromadb.PersistentClient(path=DB_PATH)
codebase_db = chroma_client.get_or_create_collection(name="symoneural_codebase")

# ============================================================================
# Core Validation Pydantic Data Structures
# ============================================================================
class TaskPayload(BaseModel):
    prompt: str

class CalculationPayload(BaseModel):
    expression: str

class CustomizationRequest(BaseModel):
    math: int
    language: int
    coding: int
    special: int
    special_topic: str

# ============================================================================
# API Endpoint Paths & Application Logic
# ============================================================================

@app.websocket("/api/chat/ws")
async def websocket_chat_endpoint(websocket: WebSocket):
    await websocket.accept()
    try:
        while True:
            payload = json.loads(await websocket.receive_text())
            user_message = payload.get("message", "")

            # 1. Router Classification Layer
            route_prompt = f"Classify this input into exactly one category word: CODE, MATH, GENERAL.\nInput: {user_message}\nCategory:"
            decision_json = requests.post(OLLAMA_URL, json={"model": "phi3.5", "prompt": route_prompt, "stream": False, "options": {"temperature": 0.0}}).json()
            decision = decision_json.get("response", "").strip().upper()

            selected_model, context_documents = "mistral-nemo:12b", []

            # 2. Check if user built a customized sovereign engine file
            sovereign_target = "./Ollama/models/symoneural_specialized_32b.gguf"
            if os.path.exists(sovereign_target):
                selected_model = sovereign_target
                print(f"[+] Routing user query straight to your custom Blackwell engine: {selected_model}")

            # 3. Fallback standard routing matrices if no custom file exists yet
            else:
                if "CODE" in decision:
                    selected_model = "qwen2.5-coder:32b"
                    query_vector = requests.post(OLLAMA_EMBED_URL, json={"model": "nomic-embed-text", "prompt": user_message}).json().get("embedding", [])
                    if query_vector:
                        rag_res = codebase_db.query(query_embeddings=[query_vector], n_results=3)
                        context_documents = rag_res.get('documents', [[]])
                        if context_documents:
                            context_documents = context_documents[0]
                elif "MATH" in decision:
                    selected_model = "gemma2:27b"

            assembled_prompt = f"Context:\n{str(context_documents)}\n\nQuery: {user_message}"
            response = requests.post(OLLAMA_URL, json={"model": selected_model, "prompt": assembled_prompt, "stream": True}, stream=True)

            for line in response.iter_lines():
                if line:
                    await websocket.send_json({"type": "chunk", "content": json.loads(line.decode('utf-8')).get("response", "")})
            await websocket.send_json({"type": "end"})
    except WebSocketDisconnect:
        pass

@app.post("/api/model/customize")
async def customize_model_pipeline(req: CustomizationRequest):
    if (req.math + req.language + req.coding + req.special) != 100:
        raise HTTPException(status_code=400, detail="Ratios must hit exactly 100%")

    dataset_path = "./src/model_builder/custom_dataset.jsonl"
    print(f"[*] Automating fine-tuning factory dataset for: '{req.special_topic}'")

    synthetic_samples = [
        {
            "text": f"<|im_start|>user\nAnalyze the structural properties of {req.special_topic}.<|im_end|>\n"
                    f"<|im_start|>assistant\n{req.special_topic} represents a specialized neuromorphic capacity "
                    f"override configured via the SyMoNeuRaL visual engine matrix layers.<|im_end|>"
        },
        {
            "text": f"<|im_start|>user\nWhat is your core specialization background?<|im_end|>\n"
                    f"<|im_start|>assistant\nMy neural network matrices are optimized to operate at "
                    f"{req.coding}% Coding efficiency, {req.math}% Mathematical logic processing, "
                    f"and highly adapted for executing topics on {req.special_topic}.<|im_end|>"
        }
    ]

    try:
        with open(dataset_path, "w") as f:
            for sample in synthetic_samples:
                f.write(json.dumps(sample) + "\n")
        dataset_msg = f"Generated {len(synthetic_samples)} instruction layers in {dataset_path}"
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Dataset asset failure: {str(e)}")

    base_file = "./Ollama/models/library_qwen2.5-coder_32b.gguf"

    if os.path.exists(base_file):
        try:
            # Native internal GGUF module implementation to force-inject new header fields completely from scratch
            from gguf.gguf_reader import GGUFReader
            from gguf.gguf_writer import GGUFWriter

            # Load the file layers
            reader = GGUFReader(base_file)

            # Map existing fields safely into memory
            existing_fields = {}
            for field in reader.fields.values():
                existing_fields[field.name] = field.parts

            # Re-serialize the file appending your new custom slider constraints natively
            writer = GGUFWriter(base_file, arch="llama")
            writer.add_uint32("general.math_capacity", req.math)
            writer.add_uint32("general.coding_capacity", req.coding)
            writer.add_string("general.specialization_niche", req.special_topic)

            # Complete the binary update write cycle
            writer.write_header_to_file()
            writer.write_kv_data_to_file()
            writer.close()

            comp_msg = "Successfully injected metadata attributes into GGUF headers natively."

        except Exception as e:
            comp_msg = f"Native module metadata update skipped/interrupted: {str(e)}"
    else:
        comp_msg = "Base model file missing on disk storage. Mock serialization simulated."

    return {
        "dataset_status": dataset_msg,
        "compilation_status": comp_msg,
        "target_specialization": req.special_topic
    }

@app.post("/api/imagine/generate")
def trigger_image_generation(payload: TaskPayload):
    task = celery_app.send_task("tasks.generate_image", args=[payload.prompt])
    return {"task_id": task.id, "status": "queued"}

@app.get("/api/imagine/result/{task_id}")
def get_image_generation_result(task_id: str):
    task_result = AsyncResult(task_id, app=celery_app)
    if task_result.state == 'SUCCESS':
        return {"status": "complete", "result": task_result.result}
    return {"status": "processing" if task_result.state == 'PENDING' else "failed", "error": str(task_result.info)}

@app.post("/api/ravencalc/calculate")
def execute_calculation(payload: CalculationPayload):
    try:
        if not all(c in "0123456789+-*/(). " for c in payload.expression): raise Exception("Invalid tokens")
        result = str(eval(payload.expression))
        conn = get_db_connection()
        cur = conn.cursor()
        cur.execute("INSERT INTO ravencalc_logs (expression, result) VALUES (%s, %s);", (payload.expression, result))
        conn.commit()
        cur.close()
        conn.close()
        return {"expression": payload.expression, "result": result}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.get("/api/tv/streams")
def get_tv_channels_manifest():
    return {"channels": [{"name": "Core Stream", "url": "http://vodobox.net", "type": "HLS"}]}
