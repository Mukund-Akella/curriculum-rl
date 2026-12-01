# AWS infrastructure (Terraform)

Provisions everything the `backend/` service needs to run on AWS: ECS Fargate
(one service for the FastAPI `backend`, one for the `celery` worker — mirroring
`docker-compose.yml`), RDS Postgres, ElastiCache Redis, an EFS volume shared by
both ECS services in place of the local `models_data` volume, an Application
Load Balancer, and an ECR repo to push images to.

Nothing here has been applied yet. This is config only, safe to read through —
running it against a real AWS account is a separate, deliberate step covered
below.

## Phase 0 — AWS account and IAM (one-time, console only)

Terraform needs credentials before it can do anything, and there's no way to
script account creation itself:

1. Sign up at [aws.amazon.com](https://aws.amazon.com) if you don't already
   have an account. AWS asks for a card on file even within the free tier.
2. Turn on a billing alert so an unexpected cost doesn't go unnoticed: Billing
   Console → Billing preferences → enable "Receive Billing Alerts", then
   CloudWatch → Alarms → create one on `EstimatedCharges` for a threshold like
   $20.
3. Don't use the root account day-to-day. Go to IAM → Users → create a user
   (e.g. `terraform-admin`) → attach the `AdministratorAccess` policy directly
   (fine for a personal project; a real team would scope this down) → Security
   credentials tab → create an access key → choose "Command Line Interface
   (CLI)" as the use case → save the Access Key ID and Secret Access Key
   somewhere safe (a password manager, not a repo file).

## Phase 1 — local tools

```bash
brew install awscli
brew tap hashicorp/tap && brew install hashicorp/tap/terraform

aws configure
# AWS Access Key ID: <from Phase 0>
# AWS Secret Access Key: <from Phase 0>
# Default region: us-east-1
# Default output format: json

aws sts get-caller-identity   # should print your account id / user arn back
```

## Phase 2 — provision the infrastructure

```bash
cd infra/terraform
cp terraform.tfvars.example terraform.tfvars
# edit terraform.tfvars — set a real db_password. This file is gitignored.

terraform init
terraform plan    # review what it intends to create before applying anything
terraform apply
```

This creates real, billable AWS resources. See cost estimate below before
running `apply`.

`apply` finishes with outputs including `ecr_repository_url` and
`backend_url` — save these, you'll need them next.

## Phase 3 — build and push the image

The ECS services are created by `apply` above, but they have nothing to run
yet — the ECR repo is empty. Build and push the existing `backend/Dockerfile`
to it:

```bash
cd ../..   # back to repo root — Dockerfile expects this as build context

aws ecr get-login-password --region us-east-1 | \
  docker login --username AWS --password-stdin <account-id>.dkr.ecr.us-east-1.amazonaws.com

docker build -f backend/Dockerfile -t <ecr_repository_url>:latest .
docker push <ecr_repository_url>:latest
```

ECS won't automatically notice a new `:latest` push — force both services to
redeploy and pull it:

```bash
aws ecs update-service --cluster curriculum-rl-cluster --service curriculum-rl-backend --force-new-deployment
aws ecs update-service --cluster curriculum-rl-cluster --service curriculum-rl-worker  --force-new-deployment
```

Give it a couple of minutes, then hit `<backend_url>/health` — it should
return `{"status": "ok"}`.

## Estimated cost

Running continuously, roughly. These are rough us-east-1 on-demand estimates;
check current prices in the AWS Pricing Calculator before applying.

| Resource | ~Monthly cost |
|---|---|
| ECS Fargate, 2 services × 0.5 vCPU/1GB, 24/7 | ~$36 |
| Public IPv4 addresses: one per ALB subnet (6 in us-east-1's default VPC) plus one per Fargate task | ~$29 |
| Application Load Balancer | ~$16–22, including usage |
| RDS db.t4g.micro + 20GB gp3 | ~$14 |
| ElastiCache cache.t4g.micro | ~$12 |
| Secrets Manager, CloudWatch Logs, ECR and EFS storage | ~$2, usage-based |
| **Total** | **roughly $105–120/month** if left running |

Some of these may be covered by free-tier credits or 12-month offers, depending
on when your AWS account was created. None of the large items are always free.

This is not a "set it and forget it" personal-project price. When you're not
actively using it:

```bash
# Scale compute to zero without tearing down the DB/network (cheaper, resumable):
aws ecs update-service --cluster curriculum-rl-cluster --service curriculum-rl-backend --desired-count 0
aws ecs update-service --cluster curriculum-rl-cluster --service curriculum-rl-worker  --desired-count 0

# Or tear everything down (cheapest, but you'll re-provision from scratch next time):
terraform destroy
```

## What's not here yet

- No domain name or TLS — `backend_url` is plain HTTP on the ALB's own
  `*.elb.amazonaws.com` DNS name. A real domain needs Route 53 + an ACM
  certificate + an HTTPS listener, deliberately left out for now.
- No CD wiring — this is the environment CD would deploy *into*, once you're
  ready to have the CI pipeline build/push/redeploy automatically instead of
  the manual `docker push` + `update-service --force-new-deployment` above.
- The frontend isn't deployed here at all — this stack is backend-only.
