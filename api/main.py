"""FastAPI application for the React/Vite Stage 1 frontend."""

import logging

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from api.routes.health import router as health_router
from api.routes.research import router as research_router

# Shows the agent's per-step timings next to uvicorn's logs; other libraries stay at WARNING.
logging.basicConfig(format="%(levelname)s:     %(message)s")
logging.getLogger("src").setLevel(logging.INFO)

app = FastAPI(title="KPMG Research Intelligence API", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

app.include_router(health_router)
app.include_router(research_router)
