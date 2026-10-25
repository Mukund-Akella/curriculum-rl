variable "aws_region" {
  description = "AWS region to deploy into"
  type        = string
  default     = "us-east-1"
}

variable "project_name" {
  description = "Name prefix applied to all resources"
  type        = string
  default     = "curriculum-rl"
}

variable "db_username" {
  description = "Master username for the RDS Postgres instance"
  type        = string
  default     = "curriculum_rl"
}

variable "db_password" {
  description = "Master password for the RDS Postgres instance. Set via terraform.tfvars (gitignored) or a TF_VAR_db_password env var — never commit this."
  type        = string
  sensitive   = true
}

variable "db_name" {
  description = "Initial database name"
  type        = string
  default     = "curriculum_rl"
}

variable "container_port" {
  description = "Port the FastAPI backend listens on"
  type        = number
  default     = 8000
}

variable "backend_image_tag" {
  description = "Docker image tag to deploy from the ECR repo this stack creates"
  type        = string
  default     = "latest"
}
