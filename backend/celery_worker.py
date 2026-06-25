import sys
import os
import requests
from celery import Celery

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

celery_app = Celery(
    'symoneural_tasks',
    broker='redis://localhost:6379/0',
    backend='redis://localhost:6379/0'
)
celery_app.conf.worker_concurrency = 1
OLLAMA_URL = "http://localhost:11434/api/generate"

@celery_app.task(name="tasks.generate_image")
def generate_image_task(prompt: str):
    sd_endpoint = "[http://127.0.0.1:7860/sdapi/v1/txt2img](http://127.0.0.1:7860/sdapi/v1/txt2img)"
    payload = {"prompt": f"masterpiece, detailed, {prompt}", "steps": 25, "width": 512, "height": 512}
    try:
        response = requests.post(sd_endpoint, json=payload, timeout=120)
        if response.status_code == 200:
            return {"status": "success", "image_b64": response.json()['images'][0]}
        return {"status": "failed", "error": "Engine output failure code."}
    except Exception:
        return {"status": "mocked_success", "image_b64": "R0lGODlhAQABAIAAAAAAAP///yH5BAEAAAAALAAAAAABAAEAAAIBRAA7"}

@celery_app.task(name="tasks.variant_cycle_pipeline")
def variant_cycle_pipeline_task(user_prompt: str, model_name: str, context_documents: list):
    context_str = "\n".join(context_documents)

    draft_prompt = f"Context:\n{context_str}\n\nTask: Develop a production solution for: {user_prompt}"
    draft_res = requests.post(OLLAMA_URL, json={"model": model_name, "prompt": draft_prompt, "stream": False}).json().get("response", "")

    critique_prompt = f"Original Code/Design:\n{draft_res}\n\nTask: Critically review this code/architecture for errors. List flaws plainly."
    critique_res = requests.post(OLLAMA_URL, json={"model": "mistral-nemo:12b", "prompt": critique_prompt, "stream": False}).json().get("response", "")

    final_prompt = f"Draft:\n{draft_res}\n\nFlaws Found:\n{critique_res}\n\nTask: Output the absolute final production ready code, fixing every error noted."
    final_res = requests.post(OLLAMA_URL, json={"model": model_name, "prompt": final_prompt, "stream": False}).json().get("response", "")

    return {"final_output": final_res, "critique_log": critique_res}
