# SyMoNeuRaL Local AI Architecture

This repository contains the end-to-end configuration, setup guide, and production source code for the SyMoNeuRaL Local AI Architecture. This framework coordinates local LLM execution, vector ingestion of embedded source code, serialized GPU tasks (Stable Diffusion), and a lightweight unified web application layer. It operates strictly locally with zero external API dependencies.

## 1. System Architecture Overview

```text
                      [ Client Browser ]
                              │
                      ( Cloudflare Proxy )
                              │ (Port 80/443)
                      [ Apache2 Reverse Proxy ]
                              │
            ┌─────────────────┴─────────────────┐
            │ (Static Assets)                   │ (API Requests / WebSockets)
    [ Frontend SPA ]                    [ FastAPI Backend Engine ]
                                                │
                ┌───────────────────────────────┼───────────────────────────────┐
                │ (Vector Search)               │ (Relational Data)             │ (Task Queue)
        [ ChromaDB Engine ]             [ PostgreSQL Database ]          [ Redis Broker ]
                │                                                               │
        (nomic-embed-text)                                              [ Celery Worker ]
                                                                                │ (Concurrency=1)
                                                                        ┌───────┴───────┐
                                                                        │               │
                                                                 [ Ollama LLMs ] [ Stable Diffusion ]

````

## 2\. Directory Topology

``` text
symoneural-web/
├── .env                      
├── .gitignore                
├── requirements.txt          
├── infrastructure/    
│   └── symoneural.conf       
├── backend/    
│   ├── ingest_codebase.py     
│   ├── celery_worker.py       
│   └── main.py               
└── frontend/    
    ├── index.html            
    ├── css/    
    │   └── style.css         
    └── js/    
        └── app.js  
```

## 3\. Quick Start

### Prerequisites

  - **Ollama**: Ensure the daemon is running (`sudo systemctl start ollama`).
  - **Stable Diffusion (Automatic1111)**: Ensure the API is active on port 7860.
  - **PostgreSQL & Redis**: Ensure services are active and reachable.

### Initialization Steps

1.  **Provision Databases**:
    
    ``` bash
    sudo -u postgres psql -c "CREATE USER google WITH PASSWORD 'YOUR_SECURE_PASSWORD';"
    sudo -u postgres psql -c "CREATE DATABASE symoneural_apps OWNER google;"
    
    ```

2.  **Setup Dependencies**:
    
    ``` bash
    python3 -m venv ~/symoneural_env
    source ~/symoneural_env/bin/activate
    pip install -r requirements.txt
    
    ```

3.  **Ingest Vector Data**:
    
    ``` bash
    python3 backend/ingest_codebase.py
    
    ```

4.  **Launch Services**:
    
    ``` bash
    # In separate terminals or systemd services:
    celery -A celery_worker.celery_app worker --loglevel=info
    uvicorn main:app --host 127.0.0.1 --port 8000
    
    ```

## License

This project is intended for local, private development.

``` 
 
```
# SyMoNeuRaL_Local-_AI_Architecture
This file documents the SyMoNeuRaL Local AI Architecture, a full-stack deployment workflow designed to provide an end-to-end, localized AI environment with zero external API dependencies. It serves as a master configuration guide for setting up a unified web application layer on local hardware, specifically optimized for an NVIDIA RTX 5070 Ti.1
