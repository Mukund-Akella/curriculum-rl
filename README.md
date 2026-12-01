# Curriculum RL — Wheeled Robot Terrain Traversal

A from-scratch implementation of curriculum reinforcement learning applied to wheeled robot locomotion in MuJoCo. A two-wheeled robot learns to traverse increasingly difficult procedurally generated terrain using PPO, with an automatic curriculum scheduler that promotes difficulty based on rolling success rate.

**Key result: Curriculum learning achieved 15% higher episode survival on difficulty-5 terrain compared to direct training, using 77% less difficulty-5 training data.**

---

## Demo

### Training Curves

![Training Curves](frontend/public/training_curves.png)
_Episode-by-episode performance for curriculum vs. baseline, with dashed markers showing difficulty promotions._

### Difficulty Progression

![Difficulty Progression](frontend/public/difficulty_progression.png)
_Terrain difficulty stepping up as the policy improves, with episode length responding to each promotion._

### Robot Trajectory

![Robot Trajectory](frontend/public/trajectory.png)
_Top-down path of the trained robot colored by elevation — blue is low, red is high._

---

## Results

| Condition                | Avg Episode Length on Difficulty 5 | Timesteps on Difficulty 5 |
| ------------------------ | ---------------------------------- | ------------------------- |
| Curriculum (ours)        | **461 steps**                      | ~11,500                   |
| Baseline (no curriculum) | 400 steps                          | 50,000                    |

The curriculum policy achieved 15% higher survival on the hardest terrain despite spending 77% fewer timesteps training on it. The scheduler promoted through all 5 difficulty levels over ~100 episodes, with the characteristic dip-and-recover pattern visible at each promotion.

---

## How It Works

### Terrain System

Terrain is a 100x100 MuJoCo heightfield generated procedurally at 5 difficulty levels:

- **Level 1** — nearly flat, Gaussian smoothing sigma=4
- **Level 3** — moderate slopes and bumps, sigma=1.8
- **Level 5** — rough uneven terrain, minimal smoothing sigma=1

Higher difficulty means both larger random elevation values and less smoothing, producing sharper and more unpredictable terrain.

### Curriculum Scheduler

After every episode the scheduler checks the last 20 episodes. If 70% or more lasted at least 350 steps, the robot is promoted to the next difficulty level and terrain is immediately regenerated. The window resets on promotion so the next level is evaluated independently.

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

### Action Space (2 dimensions)

Left and right wheel torques in [-1, 1], scaled by gear ratio of 1 inside MuJoCo.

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

## Tech Stack

- [MuJoCo 3.10](https://mujoco.readthedocs.io/) — physics simulation
- [Gymnasium](https://gymnasium.farama.org/) — RL environment interface
- [Stable-Baselines3](https://stable-baselines3.readthedocs.io/) — PPO implementation
- [React](https://react.dev/) + [Recharts](https://recharts.org/) — frontend dashboard
- Python 3.11

## References

- Schulman et al. — [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347) (2017)
- Narvekar et al. — [Curriculum Learning for Reinforcement Learning Domains](https://arxiv.org/abs/2003.04960) (2020)
