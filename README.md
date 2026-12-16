# Curriculum RL — Wheeled Robot Terrain Traversal

A from-scratch implementation of curriculum reinforcement learning applied to wheeled robot locomotion in MuJoCo. A four-wheeled robot learns to traverse increasingly difficult procedurally generated terrain using PPO, with an automatic curriculum scheduler that promotes difficulty based on rolling success rate.

**Results from the earlier version of the environment are outdated. See [Results](#results).**

---

## Demo

### Training Curves

![Training Curves](frontend/public/training_curves.png)
_Episode-by-episode performance for curriculum vs. baseline, with dashed markers showing difficulty promotions._

### Difficulty Progression

![Difficulty Progression](frontend/public/difficulty_progression.png)
_Terrain difficulty stepping up as the policy improves, with episode length responding to each promotion._

### Robot Trajectory

![Robot Trajectory](frontend/public/robot_trajectory.png)
_Top-down path of the trained robot colored by elevation — blue is low, red is high._

_These charts and images were generated from an earlier version of the environment._

---

## Results

Results from the earlier version of the environment are outdated. They were measured before the robot physics and the success criterion changed (commit `ac7cfdd`), so they no longer apply. The curriculum-vs-baseline comparison needs to be re-run with the current environment and multiple seeds.

---

## How It Works

### Terrain System

Terrain is a 100x100 MuJoCo heightfield generated procedurally at 5 difficulty levels:

- **Level 1** — nearly flat, Gaussian smoothing sigma=4
- **Level 3** — moderate slopes and bumps, sigma=1.8
- **Level 5** — rough uneven terrain, minimal smoothing sigma=1

Higher difficulty means both larger random elevation values and less smoothing, producing sharper and more unpredictable terrain.

### Curriculum Scheduler

After every episode the scheduler checks the last 20 episodes. If 70% or more drove at least 2.0 meters forward, the robot is promoted to the next difficulty level and terrain is immediately regenerated. The window resets on promotion so the next level is evaluated independently.

### Reward Function

Two components per timestep:

- **Velocity reward** — forward velocity clipped at 0.7 per step
- **Stability reward** — cosine of the chassis tilt, 1.0 when upright, decreasing as the robot tilts (turning does not affect it)

Tipping over costs a one-off penalty of 100. Episode terminates at 90 degrees of tilt, or after 200 steps (4 simulated seconds). The policy acts at 50 Hz, once every 10 physics steps.

### Observation Space (22 dimensions)

| Index | Value                       |
| ----- | --------------------------- |
| 0     | z position (chassis height) |
| 1     | vx (lateral velocity)       |
| 2     | vy (forward velocity)       |
| 3-6   | quaternion (w, qx, qy, qz)  |
| 7-21  | terrain heights ahead, relative to the chassis |

### Action Space (4 dimensions)

One torque per wheel in [-1, 1], scaled by gear ratio of 1 inside MuJoCo.

---

## Setup

```bash
git clone https://github.com/Mukund-Akella/curriculum-rl.git
cd curriculum-rl
python3 -m venv venv
source venv/bin/activate
pip install mujoco gymnasium stable-baselines3 scipy numpy matplotlib
```

Before running `docker-compose up`, copy `.env.example` to `.env` and fill in your own values:

```bash
cp .env.example .env
```

## Running

```bash
PYTHONPATH=. python training/train.py          # curriculum training
PYTHONPATH=. python training/train_baseline.py # baseline training
PYTHONPATH=. python training/evaluate.py       # log robot trajectory
cd frontend && npm install && npm start         # launch dashboard
```

## Model storage (S3)

Trained models are saved to `/app/models` and can also be copied to S3, so evaluation works on a worker that didn't train the model. Set `MODELS_S3_BUCKET` in `.env` to switch it on. If it's unset or empty, models stay local-only.

```bash
MODELS_S3_BUCKET=your-bucket-name
AWS_ACCESS_KEY_ID=...        # or leave blank to use ~/.aws or an IAM role
AWS_SECRET_ACCESS_KEY=...
AWS_DEFAULT_REGION=us-east-1
```

Each model is stored at `models/run_{id}.zip`. Give the credentials only this policy:

```json
{
  "Version": "2012-10-17",
  "Statement": [{
    "Effect": "Allow",
    "Action": ["s3:PutObject", "s3:GetObject", "s3:DeleteObject"],
    "Resource": "arn:aws:s3:::YOUR_BUCKET/models/*"
  }]
}
```

Set an AWS Budgets alarm on the account. Models are about 150 KB each, so storage cost should be negligible, and the alarm catches mistakes.

Deleting a run returns 409 Conflict while it's pending, running or evaluating. Otherwise the database rows are deleted, then the local model file and S3 object are removed on a best-effort basis: a cleanup failure is logged and the delete still succeeds.

`infra/terraform` has a reviewed AWS deployment (ECS Fargate, RDS, ElastiCache, ALB) that is deliberately not applied. It would cost roughly $105-120/month running 24/7; see `infra/terraform/README.md`.

## Monitoring

Prometheus and Grafana start with the rest of the stack:

```bash
docker compose up -d --build
```

| What | URL |
| ---- | --- |
| Grafana dashboard | http://localhost:3001 (opens without a login; view only) |
| Prometheus | http://localhost:9090 |
| Stalled-run alert | http://localhost:9090/alerts |
| API metrics | http://localhost:8000/metrics |

Grafana and Prometheus only accept connections from your own machine. To edit the dashboard, sign in as `admin` / `admin`, then export the JSON over `monitoring/grafana/provisioning/dashboards/curriculum-rl.json`; changes made only in the browser aren't kept.

<!-- TODO: save a screenshot as docs/grafana-dashboard.png, then replace this line with: ![Grafana dashboard](docs/grafana-dashboard.png) -->
_Screenshot placeholder: Grafana dashboard during a training run._

### Dashboard panels

| Panel | Shows |
| ----- | ----- |
| API request rate | Requests per second by route |
| API latency (p50 / p99) | Median and 99th-percentile response time, estimated from histogram buckets |
| API error rate | 4xx and 5xx responses per second, by route and status code |
| Celery queue depth | Tasks waiting for a free worker process |
| Average task duration | Mean run time of all tasks finished since the worker started |
| Failures | Failed Celery tasks, and training runs that failed or stalled |
| Curriculum level by run | Current terrain level, 1-5 |
| Success rate by run | Share of the last 20 episodes that drove at least 2 m. Unlike the scheduler's window, it doesn't reset on promotion |
| Latest episode reward by run | Reward of each run's most recent episode |

Prometheus's own requests to `/metrics` are left out of the API numbers. A finished run stays on the dashboard for an hour.

### How the metrics are collected

- **Celery tasks:** each worker runs tasks in child processes, so metrics kept in the parent's memory would stay empty. The worker uses `prometheus-client`'s multiprocess mode: children write to a shared directory and the parent serves the merged result on port 9100, inside the Compose network only. This needs no extra service, unlike celery-exporter.
- **Run progress and queue depth:** these are kept in Redis and exported by the API, so they stay visible when a worker dies.
- **Queue depth** counts Redis's `unacked` messages as well as the queue itself. Celery hands workers tasks before they can start them, so the queue's length alone can read 0 while runs are waiting.

### Stalled-run alert

`StalledTrainingRun` fires when an unfinished run has had no completed episode for 10 minutes, for example because its worker was killed. It shows up in Prometheus; no Alertmanager is set up, so nothing is sent by email or chat. Such a run stays `running` in the database. To clear the alert, and make the run deletable, mark it failed (the alert goes away within about 30 seconds):

```bash
curl -X PATCH localhost:8000/api/runs/RUN_ID/status -H 'Content-Type: application/json' -d '{"status": "failed"}'
```

## Tech Stack

- [MuJoCo 3.10](https://mujoco.readthedocs.io/) — physics simulation
- [Gymnasium](https://gymnasium.farama.org/) — RL environment interface
- [Stable-Baselines3](https://stable-baselines3.readthedocs.io/) — PPO implementation
- [React](https://react.dev/) + [Recharts](https://recharts.org/) — frontend dashboard
- [Prometheus](https://prometheus.io/) + [Grafana](https://grafana.com/) — monitoring
- Python 3.11

## References

- Schulman et al. — [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347) (2017)
- Narvekar et al. — [Curriculum Learning for Reinforcement Learning Domains](https://arxiv.org/abs/2003.04960) (2020)
