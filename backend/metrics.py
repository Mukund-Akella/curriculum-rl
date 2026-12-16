"""
Prometheus metrics for the API, the Celery worker and training runs.

Two places are scraped:
- the API's /metrics: HTTP metrics, plus queue depth and per-run progress read
  from Redis. Those live in Redis so they stay visible when a worker dies.
- the worker's metrics port: task metrics. Tasks run in Celery's child
  processes, so prometheus_client's multiprocess mode merges their numbers.
"""

import logging
import os
import time
from collections import deque

import redis
from celery.signals import task_failure, task_postrun, task_prerun, task_success, worker_ready
from prometheus_client import CollectorRegistry, Counter, Histogram, start_http_server
from prometheus_client.core import CounterMetricFamily, GaugeMetricFamily
from prometheus_client.multiprocess import MultiProcessCollector

logger = logging.getLogger(__name__)

WORKER_METRICS_PORT = 9100
CELERY_QUEUE = "celery"

# Keep in sync with the StalledTrainingRun rule in monitoring/alerts.yml.
STALLED_AFTER_SECONDS = 600
SUCCESS_WINDOW = 20
# Finished runs stay exported this long, so their final values get scraped.
FINISHED_RUN_TTL_SECONDS = 3600

RUN_KEY_PREFIX = "metrics:training_run:"
PROBLEMS_KEY = "metrics:training_run_problems"


# ---------- HTTP (API process) ----------

HTTP_REQUESTS = Counter(
    "http_requests_total", "HTTP requests by route and status code.", ["method", "route", "status"]
)
HTTP_DURATION = Histogram(
    "http_request_duration_seconds", "HTTP request latency.", ["method", "route"],
    buckets=(0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10),
)


async def http_metrics_middleware(request, call_next):
    # Prometheus's own scrapes would otherwise dominate the latency numbers.
    if request.url.path == "/metrics":
        return await call_next(request)

    start = time.perf_counter()
    status = 500  # what the client gets if the handler raises
    try:
        response = await call_next(request)
        status = response.status_code
        return response
    finally:
        # The route template, not the URL, so /api/runs/1 and /api/runs/2 share a series.
        route = getattr(request.scope.get("route"), "path", "unmatched")
        HTTP_REQUESTS.labels(request.method, route, status).inc()
        HTTP_DURATION.labels(request.method, route).observe(time.perf_counter() - start)


# ---------- Celery tasks (worker processes) ----------

TASK_DURATION = Histogram(
    "celery_task_duration_seconds", "Celery task run time.", ["task"],
    buckets=(1, 5, 15, 30, 60, 120, 300, 600, 1200, 1800, 3600, 7200, 14400),
)
TASK_SUCCESSES = Counter("celery_task_successes_total", "Celery tasks that succeeded.", ["task"])
TASK_FAILURES = Counter("celery_task_failures_total", "Celery tasks that failed.", ["task"])

_task_started = {}


@task_prerun.connect
def _on_task_start(task_id, **kwargs):
    _task_started[task_id] = time.perf_counter()


@task_postrun.connect
def _on_task_end(task_id, task, **kwargs):
    started = _task_started.pop(task_id, None)
    if started is not None:
        TASK_DURATION.labels(task.name).observe(time.perf_counter() - started)


@task_success.connect
def _on_task_success(sender, **kwargs):
    TASK_SUCCESSES.labels(sender.name).inc()


# Also sent by the parent process when a child is killed (e.g. out of memory).
@task_failure.connect
def _on_task_failure(sender, **kwargs):
    TASK_FAILURES.labels(sender.name).inc()


@worker_ready.connect
def _serve_worker_metrics(**kwargs):
    if not os.environ.get("PROMETHEUS_MULTIPROC_DIR"):
        return
    registry = CollectorRegistry()
    MultiProcessCollector(registry)
    start_http_server(WORKER_METRICS_PORT, registry=registry)


# ---------- Training runs (written by the worker, exported by the API) ----------

class RunProgress:
    """Records one training run's progress in Redis. Never raises: metrics must not stop training."""

    def __init__(self, redis_connection, run_id):
        self.redis = redis_connection
        self.key = f"{RUN_KEY_PREFIX}{run_id}"
        self.recent = deque(maxlen=SUCCESS_WINDOW)

    def start(self, level):
        self._write(lambda pipe: pipe.delete(self.key).hset(
            self.key, mapping={"active": 1, "level": level, "last_progress": time.time()}))

    def record_episode(self, level, reward, success):
        self.recent.append(bool(success))
        self._write(lambda pipe: pipe.hset(self.key, mapping={
            "active": 1,
            "level": level,
            "reward": float(reward),
            "success_rate": sum(self.recent) / len(self.recent),
            "last_progress": time.time(),
        }).hdel(self.key, "stalled"))

    def finish(self, failed=False):
        def commands(pipe):
            pipe.hset(self.key, "active", 0).expire(self.key, FINISHED_RUN_TTL_SECONDS)
            if failed:
                pipe.hincrby(PROBLEMS_KEY, "failed", 1)
        self._write(commands)

    def forget(self):
        self._write(lambda pipe: pipe.delete(self.key))

    def _write(self, add_commands):
        try:
            with self.redis.pipeline() as pipe:
                add_commands(pipe)
                pipe.execute()
        except redis.RedisError:
            logger.exception("Failed to record metrics for %s", self.key)


class RedisCollector:
    """Reads queue depth and run progress from Redis on each scrape."""

    def __init__(self, redis_connection):
        self.redis = redis_connection

    def describe(self):
        return []  # so registering the collector doesn't need a Redis connection

    def collect(self):
        try:
            return self._read()
        except redis.RedisError:
            # Keep serving the HTTP metrics when Redis is down.
            logger.exception("Failed to read metrics from Redis")
            return []

    def _read(self):
        # Workers prefetch messages into "unacked" before starting them, so the
        # queue's length alone would miss tasks that are still waiting.
        queue_depth = GaugeMetricFamily(
            "celery_queue_depth", "Tasks waiting to start, including prefetched ones.", labels=["queue"])
        queue_depth.add_metric([CELERY_QUEUE], self.redis.llen(CELERY_QUEUE) + self.redis.hlen("unacked"))

        gauges = {
            "level": GaugeMetricFamily(
                "training_run_curriculum_level", "Current terrain level (1-5).", labels=["run_id"]),
            "success_rate": GaugeMetricFamily(
                "training_run_success_rate", "Share of the last 20 episodes that succeeded.", labels=["run_id"]),
            "reward": GaugeMetricFamily(
                "training_run_episode_reward", "Reward of the latest episode.", labels=["run_id"]),
            "last_progress": GaugeMetricFamily(
                "training_run_last_progress_timestamp_seconds",
                "When an unfinished run last made progress.", labels=["run_id"]),
        }
        for key in self.redis.scan_iter(f"{RUN_KEY_PREFIX}*"):
            run = {k.decode(): v.decode() for k, v in self.redis.hgetall(key).items()}
            run_id = key.decode().removeprefix(RUN_KEY_PREFIX)
            if run.get("active") != "1":
                run.pop("last_progress", None)  # a finished run can't stall
            elif time.time() - float(run["last_progress"]) > STALLED_AFTER_SECONDS:
                # hsetnx succeeds once per stall, so each stall is counted once.
                if self.redis.hsetnx(key, "stalled", 1):
                    self.redis.hincrby(PROBLEMS_KEY, "stalled", 1)
            for field, gauge in gauges.items():
                if field in run:
                    gauge.add_metric([run_id], float(run[field]))

        counts = self.redis.hgetall(PROBLEMS_KEY)
        problems = CounterMetricFamily(
            "training_run_problems", "Training runs that failed or stalled.", labels=["reason"])
        for reason in ("failed", "stalled"):
            problems.add_metric([reason], int(counts.get(reason.encode(), 0)))

        return [queue_depth, *gauges.values(), problems]
