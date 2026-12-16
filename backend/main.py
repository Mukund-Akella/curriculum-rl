"""
FastAPI web server — the middleman between the React frontend and all backend services.
Exposes REST endpoints for training runs, episodes, and trajectory data.
Includes a WebSocket endpoint for live training updates via Redis pub/sub.
"""

import redis
import redis.asyncio
import json
import logging
import os
from fastapi import FastAPI, HTTPException, Response, WebSocket
from database import *
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware
from prometheus_client import CONTENT_TYPE_LATEST, REGISTRY, generate_latest
from trainer import run_training, evaluate_run
from storage import MODELS_DIR, model_filename, delete_model
from metrics import RedisCollector, RunProgress, http_metrics_middleware

# A worker may still be writing episodes or the model file for runs in these states.
ACTIVE_RUN_STATUSES = {"pending", "running", "evaluating"}

logger = logging.getLogger(__name__)

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_methods=["*"],
    allow_headers=["*"],
)
app.middleware("http")(http_metrics_middleware)

# Short timeouts so a Redis outage can't hang scrapes.
metrics_redis = redis.Redis.from_url(os.environ["REDIS_URL"], socket_timeout=2, socket_connect_timeout=2)
REGISTRY.register(RedisCollector(metrics_redis))


class RunConfig(BaseModel):
    run_type: str
    total_timesteps: int
    starting_difficulty: int


class EpisodeData(BaseModel):
    episode_number: int
    episode_length: int
    difficulty: int
    reward: float
    success: bool


class TrajectoryData(BaseModel):
    step: int
    x: float
    y: float
    z: float


class StatusUpdate(BaseModel):
    status: str


@app.on_event("startup")
def startup_event():
    init_db()


@app.get("/health")
def health():
    """Liveness check for the ALB target group — deliberately does not touch the DB or Redis."""
    return {"status": "ok"}


@app.get("/metrics", include_in_schema=False)
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.get("/api/runs")
def get_all_runs():
    runs = get_runs()
    return {"runs": runs}


@app.get("/api/runs/{run_id}/episodes")
def get_all_episodes(run_id: int):
    episodes = get_episodes(run_id)
    return {"episodes": episodes}


@app.get("/api/runs/{run_id}/trajectory")
def get_run_trajectory(run_id: int):
    trajectory = get_trajectory(run_id)
    return {"trajectory": trajectory}


@app.post("/api/runs")
def create_new_run(config: RunConfig):
    run_id = create_run(config.run_type, config.total_timesteps, config.starting_difficulty)
    run_training.delay(run_id, config.run_type, config.total_timesteps, config.starting_difficulty)
    return {"run_id": run_id}


@app.post("/api/runs/{run_id}/evaluate")
def start_evaluation(run_id: int):
    evaluate_run.delay(run_id)
    return {"message": "Evaluation started"}


@app.post("/api/runs/{run_id}/episodes")
def add_episode(run_id: int, episode: EpisodeData):
    insert_episode(run_id, episode.episode_number, episode.episode_length, episode.difficulty, episode.reward, episode.success)
    return {"message": "Episode added successfully."}


@app.post("/api/runs/{run_id}/trajectory")
def add_trajectory(run_id: int, point: TrajectoryData):
    insert_trajectory(run_id, point.step, point.x, point.y, point.z)
    return {"message": "Trajectory point added successfully."}


@app.patch("/api/runs/{run_id}/status")
def update_run(run_id: int, update: StatusUpdate):
    update_run_status(run_id, update.status)
    if update.status not in ACTIVE_RUN_STATUSES:
        # Clears the stalled alert for a run whose worker died.
        RunProgress(metrics_redis, run_id).forget()
    return {"message": "Run status updated successfully."}


@app.delete("/api/runs/{run_id}")
def delete_run_endpoint(run_id: int):
    status = get_run_status(run_id)
    if status in ACTIVE_RUN_STATUSES:
        raise HTTPException(
            status_code=409,
            detail=f"Run {run_id} is {status}. Wait for it to finish before deleting it.",
        )
    delete_run(run_id)

    # The database delete already succeeded, so cleanup failures are logged, not returned.
    try:
        os.remove(os.path.join(MODELS_DIR, model_filename(run_id)))
    except FileNotFoundError:
        pass
    except OSError:
        logger.exception("Failed to remove local model file for deleted run %s", run_id)
    try:
        delete_model(run_id)
    except Exception:
        logger.exception("Failed to delete S3 model for deleted run %s", run_id)

    return {"message": "Run deleted successfully."}


@app.websocket("/ws/runs/{run_id}")
async def training_websocket(websocket: WebSocket, run_id: int):
    await websocket.accept()
    # Must be the async client: a blocking read here would freeze every other request.
    async with redis.asyncio.Redis.from_url(os.environ["REDIS_URL"]) as redis_client:
        async with redis_client.pubsub() as pubsub:
            await pubsub.subscribe("training_updates")
            async for message in pubsub.listen():
                if message["type"] == "message":
                    data = json.loads(message["data"])
                    if data["run_id"] == run_id:
                        await websocket.send_json(data)
