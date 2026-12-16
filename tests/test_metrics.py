"""
Tests for the Prometheus metrics. Redis is faked and the database is mocked,
so no running services are needed.
Run with: PYTHONPATH=. pytest tests/ -v
"""

import os
import re
import subprocess
import sys
import time
from pathlib import Path
from unittest.mock import MagicMock

import fakeredis
import pytest
import redis
from fastapi.testclient import TestClient
from prometheus_client import CollectorRegistry, generate_latest
from prometheus_client.multiprocess import MultiProcessCollector

ROOT = Path(__file__).resolve().parent.parent


class TestMetrics:

    @pytest.fixture(autouse=True)
    def api(self, tmp_path, monkeypatch):
        monkeypatch.setenv("REDIS_URL", "redis://localhost:6379/0")
        monkeypatch.delenv("MODELS_S3_BUCKET", raising=False)
        monkeypatch.syspath_prepend(str(ROOT / "backend"))
        import main
        import metrics
        import trainer

        self.main, self.metrics, self.trainer = main, metrics, trainer
        self.redis = fakeredis.FakeRedis()
        # Swap Redis inside the collector main.py registered, so /metrics itself is tested.
        for collector in list(main.REGISTRY._collector_to_names):
            if isinstance(collector, metrics.RedisCollector):
                monkeypatch.setattr(collector, "redis", self.redis)
        monkeypatch.setattr(main, "metrics_redis", self.redis)
        monkeypatch.setattr(trainer.redis.Redis, "from_url", lambda *a, **k: self.redis)
        monkeypatch.setattr(trainer, "MODELS_DIR", str(tmp_path))
        for name in ("insert_episode", "update_run_status"):
            monkeypatch.setattr(trainer, name, MagicMock())
        monkeypatch.setattr(main, "update_run_status", MagicMock())
        self.client = TestClient(main.app, raise_server_exceptions=False)

    def sample(self, series):
        """The value of one exact series on /metrics, or None if it isn't exported."""
        response = self.client.get("/metrics")
        assert response.status_code == 200
        match = re.search(rf"^{re.escape(series)} (\S+)$", response.text, re.M)
        return float(match.group(1)) if match else None

    def test_request_is_counted_and_timed(self):
        counter = 'http_requests_total{method="GET",route="/health",status="200"}'
        timer = 'http_request_duration_seconds_count{method="GET",route="/health"}'
        count, timed = self.sample(counter) or 0, self.sample(timer) or 0

        self.client.get("/health")

        assert self.sample(counter) == count + 1
        assert self.sample(timer) == timed + 1

    def test_errors_are_grouped_by_route_template_and_status(self, monkeypatch):
        """Two run ids share one series, and an unhandled exception counts as a 500."""
        monkeypatch.setattr(self.main, "get_episodes", MagicMock(side_effect=RuntimeError("db down")))
        series = 'http_requests_total{method="GET",route="/api/runs/{run_id}/episodes",status="500"}'
        before = self.sample(series) or 0

        self.client.get("/api/runs/1/episodes")
        self.client.get("/api/runs/2/episodes")

        assert self.sample(series) == before + 2

    def test_successful_training_task(self):
        """A real (tiny) training run exports task metrics and per-run gauges."""
        success = 'celery_task_successes_total{task="trainer.run_training"}'
        duration = 'celery_task_duration_seconds_count{task="trainer.run_training"}'
        successes, durations = self.sample(success) or 0, self.sample(duration) or 0

        self.trainer.run_training.apply(args=(7, "curriculum", 1, 2))

        assert self.sample(success) == successes + 1
        assert self.sample(duration) == durations + 1
        assert self.sample('training_run_curriculum_level{run_id="7"}') == 2
        assert 0 <= self.sample('training_run_success_rate{run_id="7"}') <= 1
        assert self.sample('training_run_episode_reward{run_id="7"}') is not None
        # Finished, so it must not be able to trigger the stalled alert.
        assert self.sample('training_run_last_progress_timestamp_seconds{run_id="7"}') is None

    @pytest.mark.parametrize("start, promoted", [(1, 2), (3, 4), (5, 5)])
    def test_curriculum_promotes_from_starting_difficulty(self, monkeypatch, start, promoted):
        """
        Regression: the scheduler ignored starting_difficulty, so a run started
        at level 3 dropped to 2 at its first promotion. PPO is replaced by 20
        successful episodes; the task, callback, scheduler and terrain are real.
        """
        gauge = 'training_run_curriculum_level{run_id="7"}'
        levels = []

        class TwentySuccessfulEpisodes:
            def __init__(self, policy, env, **kwargs):
                self.env = env

            def get_env(self):
                return MagicMock(envs=[MagicMock(env=self.env)])

            def learn(self, total_timesteps, callback):
                levels.append(test.sample(gauge))
                callback.model = self
                info = {"episode": {"l": 200, "r": 250.0}, "distance": 2.5}
                callback.locals = {"dones": [True], "infos": [info]}
                for _ in range(20):
                    callback._on_step()
                    levels.append(test.sample(gauge))

            def save(self, path):
                pass

        test = self
        monkeypatch.setattr(self.trainer, "PPO", TwentySuccessfulEpisodes)

        self.trainer.run_training.apply(args=(7, "curriculum", 1, start), throw=True)

        # The starting level until the 20th episode completes the window, then promoted.
        assert levels == [start] * 20 + [promoted]

    def test_failed_training_task(self, monkeypatch):
        monkeypatch.setattr(self.trainer, "TerrainEnv", MagicMock(side_effect=RuntimeError("boom")))
        series = 'celery_task_failures_total{task="trainer.run_training"}'
        before = self.sample(series) or 0

        self.trainer.run_training.apply(args=(8, "curriculum", 1, 1))

        assert self.sample(series) == before + 1
        assert self.sample('training_run_problems_total{reason="failed"}') == 1

    def test_success_rate_covers_last_20_episodes(self):
        progress = self.metrics.RunProgress(self.redis, 9)
        progress.start(1)
        for success in [False] * 10 + [True] * 15:
            progress.record_episode(1, 100.0, success)

        assert self.sample('training_run_success_rate{run_id="9"}') == 0.75

    def test_stall_is_counted_once_until_progress_resumes(self):
        stalled = 'training_run_problems_total{reason="stalled"}'
        long_ago = time.time() - self.metrics.STALLED_AFTER_SECONDS - 1
        progress = self.metrics.RunProgress(self.redis, 9)
        progress.start(1)
        assert self.sample(stalled) == 0

        self.redis.hset(progress.key, "last_progress", long_ago)
        assert self.sample(stalled) == 1
        assert self.sample(stalled) == 1

        progress.record_episode(1, 100.0, True)
        self.redis.hset(progress.key, "last_progress", long_ago)
        assert self.sample(stalled) == 2

    def test_marking_a_dead_run_failed_clears_its_alert(self):
        self.metrics.RunProgress(self.redis, 9).start(1)
        series = 'training_run_last_progress_timestamp_seconds{run_id="9"}'
        assert self.sample(series) is not None

        self.client.patch("/api/runs/9/status", json={"status": "failed"})

        assert self.sample(series) is None

    def test_queue_depth_includes_prefetched_tasks(self):
        self.redis.lpush("celery", "a", "b")
        self.redis.hset("unacked", "tag", "c")
        assert self.sample('celery_queue_depth{queue="celery"}') == 3

    def test_redis_outage_does_not_break_metrics_or_training(self, monkeypatch):
        monkeypatch.setattr(self.redis, "llen", MagicMock(side_effect=redis.ConnectionError))
        monkeypatch.setattr(self.redis, "pipeline", MagicMock(side_effect=redis.ConnectionError))

        self.metrics.RunProgress(self.redis, 9).start(1)

        assert self.client.get("/metrics").status_code == 200

    def test_stall_threshold_matches_alert_rule(self):
        rule = (ROOT / "monitoring" / "alerts.yml").read_text()
        assert f"last_progress_timestamp_seconds > {self.metrics.STALLED_AFTER_SECONDS}\n" in rule


def test_task_metrics_are_visible_across_processes(tmp_path):
    """The worker's setup: a task runs in one process and is scraped from another."""
    script = (
        "import metrics; from celery import Celery; app = Celery()\n"
        "@app.task(name='demo')\n"
        "def demo(): pass\n"
        "demo.apply()\n"
    )
    env = {**os.environ, "PROMETHEUS_MULTIPROC_DIR": str(tmp_path), "PYTHONPATH": str(ROOT / "backend")}
    subprocess.run([sys.executable, "-c", script], env=env, check=True)

    registry = CollectorRegistry()
    MultiProcessCollector(registry, path=str(tmp_path))
    output = generate_latest(registry).decode()

    assert 'celery_task_successes_total{task="demo"} 1.0' in output
    assert 'celery_task_duration_seconds_count{task="demo"} 1.0' in output


def test_open_websocket_does_not_block_other_requests(monkeypatch):
    """Regression: a blocking Redis read in the WebSocket handler froze the whole API."""
    monkeypatch.setenv("REDIS_URL", "redis://localhost:6379/0")
    monkeypatch.syspath_prepend(str(ROOT / "backend"))
    import main

    server = fakeredis.FakeServer()
    monkeypatch.setattr(
        main.redis.asyncio.Redis, "from_url", lambda *a, **k: fakeredis.FakeAsyncRedis(server=server))
    publisher = fakeredis.FakeRedis(server=server)
    monkeypatch.setattr(main, "init_db", MagicMock())

    with TestClient(main.app) as client, client.websocket_connect("/ws/runs/7") as ws:
        assert client.get("/health").status_code == 200
        while not publisher.publish("training_updates", '{"run_id": 7, "reward": 1.5}'):
            time.sleep(0.01)
        assert ws.receive_json() == {"run_id": 7, "reward": 1.5}
