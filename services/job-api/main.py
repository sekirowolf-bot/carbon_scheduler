import logging
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import os
import redis
from routes import router

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Carbon-Aware ML Scheduler API",
    description="API for submitting and monitoring ML jobs scheduled based on carbon intensity.",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router, prefix="")

@app.on_event("startup")
async def startup_event():
    logger.info("Starting up Carbon-Aware ML Scheduler API...")
    try:
        redis_host = os.environ.get('REDIS_HOST', 'redis')
        r = redis.Redis(host=redis_host, port=6379, db=0, protocol=2)
        r.ping()
        logger.info("Successfully connected to Redis.")
    except Exception as e:
        logger.error(f"Failed to connect to Redis on startup: {e}")

@app.on_event("shutdown")
async def shutdown_event():
    logger.info("Shutting down API...")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
