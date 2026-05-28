# backend/main.py
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from routers import imaging

app = FastAPI(
    title="DOCOCK Medical AI API",
    description="Phase 1 — Chest X-ray classification endpoint",
    version="0.1.0",
)

# CORS — allows the React frontend (localhost:3000) to call this API
# WHY CORS? Browsers enforce Same-Origin Policy as a security measure.
# Without this, your React app can't call your Python API.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "https://your-production-domain.com"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(imaging.router, prefix="/api/v1/imaging", tags=["imaging"])

@app.get("/health")
async def health(): 
    return {"status": "ok", "phase": 1}