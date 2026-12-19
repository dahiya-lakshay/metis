from fastapi import APIRouter
from app.api.v1.endpoints import chat, documents, ingest, analytics, health, settings

api_router = APIRouter(prefix="/api/v1")

api_router.include_router(health.router)
api_router.include_router(chat.router)
api_router.include_router(documents.router)
api_router.include_router(ingest.router)
api_router.include_router(analytics.router)
api_router.include_router(settings.router)
