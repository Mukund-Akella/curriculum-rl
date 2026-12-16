"""
Tests for curriculum-rl project.
Run with: PYTHONPATH=. pytest tests/ -v
"""

import pytest
import numpy as np
from unittest.mock import patch, MagicMock


# ============================================================
# SECTION 1 — Curriculum Scheduler Tests
# These test the core algorithm of the project
# ============================================================

from curriculum.scheduler import CurriculumScheduler

class TestCurriculumScheduler:

    def setup_method(self):
        """Create a fresh scheduler before each test."""
        self.scheduler = CurriculumScheduler(
            window_size=20,
            success_threshold=2.0,
            promotion_threshold=0.7,
            demotion_threshold=0.7
        )

    def test_should_not_promote_with_empty_window(self):
        """
        Should not promote when fewer than 20 episodes recorded.
        Prevents premature promotion on insufficient data.
        """
        for _ in range(19):
            self.scheduler.record_episode(2.5)
        assert self.scheduler.should_promote() == False

    def test_should_promote_when_70_percent_succeed(self):
        """
        Should promote when exactly 14 of 20 episodes reach 2.0 meters.
        14/20 = 70% which meets the promotion threshold.
        """
        for _ in range(14):
            self.scheduler.record_episode(2.5)
        for _ in range(6):
            self.scheduler.record_episode(1.0)
        assert self.scheduler.should_promote() == True

    def test_should_not_promote_when_below_threshold(self):
        """
        Should not promote when only 13 of 20 episodes succeed.
        13/20 = 65% which is below the 70% threshold.
        """
        for _ in range(13):
            self.scheduler.record_episode(2.5)
        for _ in range(7):
            self.scheduler.record_episode(1.0)
        assert self.scheduler.should_promote() == False

    def test_promote_increments_difficulty(self):
        """
        Promoting should increment difficulty by exactly 1.
        """
        assert self.scheduler.current_difficulty == 1
        self.scheduler.promote()
        assert self.scheduler.current_difficulty == 2

    def test_default_starts_at_level_1(self):
        """
        Without an explicit starting level, the curriculum begins at 1.
        """
        assert CurriculumScheduler().current_difficulty == 1

    def test_promote_caps_at_max_difficulty(self):
        """
        Difficulty should never exceed 5 regardless of how many times
        promote is called.
        """
        for _ in range(10):
            self.scheduler.promote()
        assert self.scheduler.current_difficulty == 5

    def test_promote_resets_episode_history(self):
        """
        After promotion, episode history should be empty so the next
        window starts fresh at the new difficulty level.
        """
        for _ in range(20):
            self.scheduler.record_episode(2.5)
        self.scheduler.promote()
        assert len(self.scheduler.episode_distances) == 0

    def test_demote_decrements_difficulty(self):
        """
        Demoting should decrement difficulty by exactly 1.
        """
        self.scheduler.promote()
        assert self.scheduler.current_difficulty == 2
        self.scheduler.demote()
        assert self.scheduler.current_difficulty == 1

    def test_demote_floors_at_difficulty_1(self):
        """
        Difficulty should never go below 1 regardless of how many times
        demote is called.
        """
        for _ in range(10):
            self.scheduler.demote()
        assert self.scheduler.current_difficulty == 1

    def test_should_demote_when_70_percent_fail(self):
        """
        Should demote when 14 of 20 episodes fall short of 2.0 meters.
        """
        for _ in range(14):
            self.scheduler.record_episode(1.0)
        for _ in range(6):
            self.scheduler.record_episode(2.5)
        assert self.scheduler.should_demote() == True

    def test_promote_and_demote_mutually_exclusive(self):
        """
        Should never be able to promote and demote simultaneously.
        If 70% succeed, cannot also have 70% fail.
        """
        for _ in range(14):
            self.scheduler.record_episode(2.5)
        for _ in range(6):
            self.scheduler.record_episode(1.0)
        assert not (self.scheduler.should_promote() and self.scheduler.should_demote())


# ============================================================
# SECTION 2 — Terrain Generation Tests
# These test that terrain output is valid for MuJoCo
# ============================================================

from envs.terrain_env import TerrainEnv, MAX_EPISODE_STEPS, ROBOT_SPAWN_CLEARANCE, TERRAIN_ELEVATION_Z, TIP_PENALTY

class TestTerrainGeneration:

    def setup_method(self):
        """Create environment once per test."""
        self.env = TerrainEnv(difficulty=1)

    def test_terrain_values_between_0_and_1(self):
        """
        All heightfield values must be between 0 and 1.
        MuJoCo scales these by the size attribute — values outside
        this range produce incorrect terrain heights.
        """
        terrain = self.env.model.hfield_data
        assert np.all(terrain >= 0.0)
        assert np.all(terrain <= 1.0)

    def test_terrain_shape_is_correct(self):
        """
        Heightfield must be exactly 10000 elements (100x100 flattened).
        MuJoCo uses nrow and ncol to interpret the flat array.
        """
        terrain = self.env.model.hfield_data
        assert len(terrain) == 10000

    def test_terrain_dtype_is_float32(self):
        """
        MuJoCo expects float64 for heightfield data.
        Wrong dtype causes incorrect physics calculations.
        """
        terrain = self.env.model.hfield_data
        assert terrain.dtype == np.float32

    def test_difficulty_5_has_less_smoothing_than_difficulty_1(self):
        """
        Higher difficulty uses lower sigma (less smoothing).
        Difficulty 5 terrain should have sharper transitions between
        adjacent grid points than difficulty 1.
        """
        results = []
        for _ in range(20):
            env1 = TerrainEnv(difficulty=1)
            env5 = TerrainEnv(difficulty=5)
            terrain1 = env1.model.hfield_data.reshape(100, 100)
            terrain5 = env5.model.hfield_data.reshape(100, 100)
            diff1 = np.mean(np.abs(np.diff(terrain1)))
            diff5 = np.mean(np.abs(np.diff(terrain5)))
            results.append(diff5 > diff1)
        assert sum(results) > 15

    def test_terrain_height_scales_with_difficulty(self):
        """
        Peak height should grow with difficulty. Scaling before normalizing
        would cancel out and leave every level the same height.
        """
        peaks = [TerrainEnv(difficulty=d).model.hfield_data.max() for d in range(1, 6)]
        assert peaks == pytest.approx([0.2, 0.4, 0.6, 0.8, 1.0])

    def test_terrain_regenerates_on_reset(self):
        """
        Terrain should be different after reset due to random generation.
        This verifies domain randomization is working.
        """
        terrain_before = self.env.model.hfield_data.copy()
        self.env.reset()
        terrain_after = self.env.model.hfield_data.copy()
        assert not np.array_equal(terrain_before, terrain_after)


# ============================================================
# SECTION 3 — Environment Tests
# These test the observation space and action space
# ============================================================

class TestEnvironment:

    def setup_method(self):
        self.env = TerrainEnv(difficulty=1)

    def test_observation_shape(self):
        """
        Observation must be exactly 22 values.
        [z, vx, vy, qw, qx, qy, qz, 15 terrain heights ahead]
        """
        obs, _ = self.env.reset()
        assert obs.shape == (22,)

    def test_terrain_sensors_follow_heading(self):
        """
        A raised half of the map at +y should fill the sensors when the robot
        faces it, and disappear from them once the robot yaws 180 degrees.
        """
        self.env.reset()
        self.env._height_grid[:50, :] = 0.0
        self.env._height_grid[50:, :] = 1.0
        z = self.env.data.qpos[2]
        assert self.env._terrain_ahead() == pytest.approx(np.full(15, TERRAIN_ELEVATION_Z - z))
        self.env.data.qpos[3:7] = [0, 0, 0, 1]
        assert self.env._terrain_ahead() == pytest.approx(np.full(15, -z))

    def test_observation_dtype(self):
        """
        Observation must be float32 to match observation_space definition.
        Type mismatch causes stable-baselines3 to crash.
        """
        obs, _ = self.env.reset()
        assert obs.dtype == np.float32

    def test_action_space_shape(self):
        """
        Action space must have 4 dimensions — one per wheel.
        """
        assert self.env.action_space.shape == (4,)

    def test_action_space_bounds(self):
        """
        All wheel torques must be bounded between -1 and 1.
        Unbounded actions cause unstable training.
        """
        assert np.all(self.env.action_space.low == -1)
        assert np.all(self.env.action_space.high == 1)

    def test_reset_returns_valid_observation(self):
        """
        Reset must return observation within defined bounds.
        """
        obs, info = self.env.reset()
        assert self.env.observation_space.contains(obs)
        assert isinstance(info, dict)

    def test_step_returns_correct_format(self):
        """
        Step must return exactly 5 values in correct types.
        Gymnasium requires (obs, reward, terminated, truncated, info).
        """
        self.env.reset()
        action = self.env.action_space.sample()
        result = self.env.step(action)
        assert len(result) == 5
        obs, reward, terminated, truncated, info = result
        assert isinstance(reward, float)
        assert isinstance(terminated, bool)
        assert isinstance(truncated, bool)
        assert isinstance(info, dict)

    def test_termination_on_tip(self):
        """
        Episode should terminate when robot tips beyond 90 degrees.
        Directly set a 120 degree roll and verify termination.
        """
        self.env.reset()
        self.env.data.qpos[3:7] = [0.5, np.sqrt(3) / 2, 0, 0]
        assert self.env._is_terminated() == True

    def test_tipping_costs_penalty(self):
        """
        The step that tips the robot should pay the one-off penalty.
        """
        self.env.reset()
        self.env.data.qpos[3:7] = [0.5, np.sqrt(3) / 2, 0, 0]
        _, reward, terminated, _, _ = self.env.step(np.zeros(4))
        assert terminated == True
        assert reward < -TIP_PENALTY + 2

    def test_no_termination_on_yaw(self):
        """
        Turning is not tipping. A 180 degree yaw while level should neither
        end the episode nor reduce the stability reward.
        """
        self.env.reset()
        self.env.data.qpos[3:7] = [0, 0, 0, 1]
        assert self.env._is_terminated() == False
        assert self.env._upright() == pytest.approx(1.0)

    def test_no_termination_when_upright(self):
        """
        Episode should not terminate when robot is upright.
        """
        self.env.reset()
        assert self.env._is_terminated() == False

    def test_truncates_at_step_limit(self):
        """
        An upright robot must still end its episode, or the curriculum
        would never see another finished episode.
        """
        self.env.reset()
        for _ in range(MAX_EPISODE_STEPS - 1):
            *_, truncated, _ = self.env.step(np.zeros(4))
            assert truncated == False
        *_, truncated, _ = self.env.step(np.zeros(4))
        assert truncated == True

    def test_full_throttle_drives_forward(self):
        """
        Equal positive torque on all wheels should roll the robot along +y,
        the direction the velocity reward pays for, without tipping or launching.

        Regression test: the wheels were flat discs on hinges that did not line
        up with +y, and undamped motors made the simulation diverge.
        """
        self.env.reset()
        for _ in range(MAX_EPISODE_STEPS // 2):
            _, _, terminated, _, _ = self.env.step(np.ones(4))
            assert terminated == False
        assert self.env.data.qpos[1] > 1.0
        assert abs(self.env.data.qpos[0]) < 0.2
        assert self.env.data.qpos[2] < 0.15

    def test_random_torque_stays_grounded(self):
        """
        Noisy actions must not launch the robot or carry it past the 2 m
        success distance.

        Regression test: at gear=10 random torque threw the robot over 20 m,
        which would have counted as driving.
        """
        self.env.reset()
        rng = np.random.default_rng(0)
        for _ in range(MAX_EPISODE_STEPS):
            *_, info = self.env.step(np.clip(rng.normal(size=4), -1, 1))
            assert self.env.data.qpos[2] < 0.2
            assert abs(info["distance"]) < 2.0

    def test_step_reports_forward_distance(self):
        """
        Info should carry distance along +y from spawn, so the
        curriculum can judge episodes by progress, not survival.
        """
        self.env.reset()
        for _ in range(MAX_EPISODE_STEPS // 2):
            *_, info = self.env.step(np.ones(4))
        assert info["distance"] == pytest.approx(self.env.data.qpos[1])
        assert info["distance"] > 1.0

    def test_spawn_height_clears_terrain_under_robot(self):
        """
        Robot should spawn ROBOT_SPAWN_CLEARANCE above the highest terrain
        under it, not at a fixed height regardless of terrain.

        Regression test: a hardcoded spawn height caused the robot to spawn
        embedded in the terrain whenever the randomly generated terrain was
        taller than that fixed height, which the contact solver then resolved
        by pushing the robot straight up out of the ground over many steps —
        visible as bouncing in place with no lateral movement.
        """
        self.env.reset()
        ground_z = self.env.data.qpos[2] - ROBOT_SPAWN_CLEARANCE
        assert ground_z >= self.env._terrain_height_at(0.0, 0.0)
        assert ground_z <= self.env._height_grid.max() * TERRAIN_ELEVATION_Z

    def test_no_deep_penetration_at_spawn(self):
        """
        No contact should show significant penetration depth right after
        reset. A large negative `dist` here means the robot spawned inside
        the terrain rather than resting on top of it.
        """
        for difficulty in range(1, 6):
            env = TerrainEnv(difficulty=difficulty)
            for _ in range(20):
                env.reset()
                for i in range(env.data.ncon):
                    assert env.data.contact[i].dist > -0.01

    def test_set_difficulty_replaces_robot_on_new_terrain(self):
        """
        Promotion happens after the auto-reset, so the robot must be placed
        again or it starts the episode inside the taller terrain.
        """
        self.env.reset()
        self.env.set_difficulty(5)
        assert self.env.difficulty == 5
        for i in range(self.env.data.ncon):
            assert self.env.data.contact[i].dist > -0.01


# ============================================================
# SECTION 4 — Model Storage Tests
# These test the optional S3 copy of trained models, against
# moto's in-memory S3 — never real AWS
# ============================================================

import boto3
from moto import mock_aws
from backend import storage

TEST_BUCKET = "test-models-bucket"


class TestModelStorage:

    @pytest.fixture(autouse=True)
    def isolated_aws(self, tmp_path, monkeypatch):
        """
        Fake credentials and a temporary models dir, with ~/.aws ignored,
        so nothing here can reach a real account or touch /app/models.
        """
        monkeypatch.setenv("AWS_ACCESS_KEY_ID", "testing")
        monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "testing")
        monkeypatch.setenv("AWS_DEFAULT_REGION", "us-east-1")
        monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(tmp_path / "no-credentials"))
        monkeypatch.setenv("AWS_CONFIG_FILE", str(tmp_path / "no-config"))
        monkeypatch.delenv("MODELS_S3_BUCKET", raising=False)
        monkeypatch.setattr(storage, "MODELS_DIR", str(tmp_path / "models"))
        self.models_dir = tmp_path / "models"
        with mock_aws():
            yield

    def write_local_model(self, run_id, content=b"model bytes"):
        self.models_dir.mkdir(exist_ok=True)
        path = self.models_dir / f"run_{run_id}.zip"
        path.write_bytes(content)
        return path

    def s3_keys(self):
        objects = boto3.client("s3").list_objects_v2(Bucket=TEST_BUCKET)
        return [obj["Key"] for obj in objects.get("Contents", [])]

    def test_upload_then_download_round_trips(self, monkeypatch):
        """
        A model uploaded by one worker should be downloadable by another
        worker with an empty models dir, byte for byte.
        """
        monkeypatch.setenv("MODELS_S3_BUCKET", TEST_BUCKET)
        boto3.client("s3").create_bucket(Bucket=TEST_BUCKET)
        path = self.write_local_model(7, b"trained policy")

        storage.upload_model(7)
        path.unlink()
        storage.download_model(7)

        assert path.read_bytes() == b"trained policy"

    def test_download_keeps_existing_local_copy(self, monkeypatch):
        """
        If the model is already on local disk, download should not overwrite it.
        """
        monkeypatch.setenv("MODELS_S3_BUCKET", TEST_BUCKET)
        boto3.client("s3").create_bucket(Bucket=TEST_BUCKET)
        path = self.write_local_model(7, b"local copy")

        storage.download_model(7)

        assert path.read_bytes() == b"local copy"

    @pytest.mark.parametrize("bucket_value", [None, ""])
    def test_unset_bucket_is_a_no_op(self, monkeypatch, bucket_value):
        """
        With no bucket configured — unset, or empty as docker-compose passes it —
        no function should create an S3 client, so local-only behavior is unchanged.
        """
        if bucket_value is not None:
            monkeypatch.setenv("MODELS_S3_BUCKET", bucket_value)
        path = self.write_local_model(7)

        with patch("backend.storage.boto3.client") as client:
            storage.upload_model(7)
            storage.download_model(8)
            storage.delete_model(7)

        client.assert_not_called()
        assert path.exists()
        assert not (self.models_dir / "run_8.zip").exists()

    def test_delete_removes_object(self, monkeypatch):
        """
        delete_model should remove the run's object from the bucket.
        """
        monkeypatch.setenv("MODELS_S3_BUCKET", TEST_BUCKET)
        boto3.client("s3").create_bucket(Bucket=TEST_BUCKET)
        self.write_local_model(7)
        storage.upload_model(7)
        assert self.s3_keys() == ["models/run_7.zip"]

        storage.delete_model(7)

        assert self.s3_keys() == []

    def test_upload_failure_does_not_raise(self, monkeypatch):
        """
        An S3 failure must not crash training: the error is logged and
        the local model is kept. Here the bucket doesn't exist.
        """
        monkeypatch.setenv("MODELS_S3_BUCKET", "bucket-that-does-not-exist")
        path = self.write_local_model(7)

        storage.upload_model(7)

        assert path.exists()

    def test_empty_region_falls_back(self, monkeypatch):
        """
        docker-compose passes an unset AWS_DEFAULT_REGION as an empty string,
        which makes boto3 build an invalid endpoint unless a region is supplied.
        """
        monkeypatch.setenv("AWS_DEFAULT_REGION", "")
        monkeypatch.setenv("MODELS_S3_BUCKET", TEST_BUCKET)
        boto3.client("s3", region_name="us-east-1").create_bucket(Bucket=TEST_BUCKET)
        path = self.write_local_model(7, b"trained policy")

        storage.upload_model(7)
        path.unlink()
        storage.download_model(7)

        assert path.read_bytes() == b"trained policy"


# ============================================================
# SECTION 5 — Run Deletion API Tests
# These test DELETE /api/runs/{run_id} with the database and
# S3 calls mocked — no Postgres, Redis or AWS needed
# ============================================================

import os
from fastapi.testclient import TestClient

BACKEND_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "backend")


class TestDeleteRunEndpoint:

    @pytest.fixture(autouse=True)
    def api(self, tmp_path, monkeypatch):
        """
        Import main the way the container does (backend/ on the path), with
        its database and S3 calls replaced and models in a temporary dir.
        """
        monkeypatch.setenv("REDIS_URL", "redis://localhost:6379/0")
        monkeypatch.syspath_prepend(BACKEND_DIR)
        import main
        self.main = main
        self.models_dir = tmp_path
        monkeypatch.setattr(main, "MODELS_DIR", str(tmp_path))
        monkeypatch.setattr(main, "get_run_status", MagicMock(return_value="completed"))
        monkeypatch.setattr(main, "delete_run", MagicMock())
        monkeypatch.setattr(main, "delete_model", MagicMock())
        self.client = TestClient(main.app)

    def write_local_model(self, run_id):
        path = self.models_dir / f"run_{run_id}.zip"
        path.write_bytes(b"model bytes")
        return path

    def test_deleting_finished_run_removes_local_file_and_s3_copy(self):
        """
        A finished run's rows, local model file and S3 copy should all go.
        """
        path = self.write_local_model(7)

        response = self.client.delete("/api/runs/7")

        assert response.status_code == 200
        self.main.delete_run.assert_called_once_with(7)
        self.main.delete_model.assert_called_once_with(7)
        assert not path.exists()

    @pytest.mark.parametrize("status", ["pending", "running", "evaluating"])
    def test_deleting_active_run_returns_409_and_removes_nothing(self, status):
        """
        A worker may still be writing to an active run, so deleting it is
        refused and nothing is touched.
        """
        self.main.get_run_status.return_value = status
        path = self.write_local_model(7)

        response = self.client.delete("/api/runs/7")

        assert response.status_code == 409
        assert status in response.json()["detail"]
        self.main.delete_run.assert_not_called()
        self.main.delete_model.assert_not_called()
        assert path.exists()

    def test_s3_failure_during_cleanup_is_logged_not_raised(self, caplog):
        """
        The database delete already succeeded, so an S3 error must not turn
        the response into an error. It is logged instead.
        """
        self.main.delete_model.side_effect = RuntimeError("S3 unavailable")
        path = self.write_local_model(7)

        response = self.client.delete("/api/runs/7")

        assert response.status_code == 200
        assert not path.exists()
        assert "Failed to delete S3 model for deleted run 7" in caplog.text

    def test_missing_local_file_is_ignored(self):
        """
        A run with no local model (never trained, or a fresh worker disk)
        still deletes cleanly and still clears any S3 copy.
        """
        response = self.client.delete("/api/runs/7")

        assert response.status_code == 200
        self.main.delete_model.assert_called_once_with(7)

    def test_unknown_run_keeps_existing_behavior(self):
        """
        A run that doesn't exist still returns success, as before this change.
        """
        self.main.get_run_status.return_value = None

        response = self.client.delete("/api/runs/999")

        assert response.status_code == 200
        self.main.delete_run.assert_called_once_with(999)
