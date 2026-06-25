# SyMoNeuRaL Local AI Architecture

SyMoNeuRaL is a full-stack, local-first AI deployment designed for end-to-end operation on local hardware with **zero external API dependencies**.

## System Context

- **Backend**: FastAPI, Celery, Redis, PostgreSQL
- **Vector Database**: ChromaDB (persistent mode)
- **AI Runtime (local endpoints only)**:
  - Ollama: `http://localhost:11434`
  - Stable Diffusion API: `http://localhost:7860`

## Hardware Target

- Primary optimization target: local NVIDIA RTX 5070 Ti hardware.

## Non-Negotiable Constraint

- Do not use OpenAI, Anthropic, or any cloud-hosted LLM/image APIs.
- All AI calls must route to local services only.

## Codebase Standards

When implementing features or fixes, align with these architectural anchors:

- `main.py`: FastAPI app lifecycle, API routing, and WebSocket entry points
- `celery_worker.py`: background task orchestration and worker stability
- `frontend/js/app.js`: browser-side fetch + WebSocket communication pattern

## Required Directory Topology

- `backend/` — FastAPI services and Celery task code
- `frontend/` — HTML/JS/CSS client code
- `infrastructure/` — deployment and environment configuration

## Engineering Priorities

1. Stability of local worker tasks
2. Performance on local NVIDIA GPU hardware
3. Strict adherence to the established WebSocket/API pattern from `main.py`
