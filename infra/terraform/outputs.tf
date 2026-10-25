output "backend_url" {
  description = "Public URL for the FastAPI backend (HTTP only — no domain/TLS set up yet)"
  value       = "http://${aws_lb.main.dns_name}"
}

output "ecr_repository_url" {
  description = "Push backend Docker images here (docker push <this>:latest)"
  value       = aws_ecr_repository.backend.repository_url
}

output "rds_endpoint" {
  description = "RDS Postgres endpoint (only reachable from inside the VPC)"
  value       = aws_db_instance.postgres.address
}

output "redis_endpoint" {
  description = "ElastiCache Redis endpoint (only reachable from inside the VPC)"
  value       = aws_elasticache_cluster.redis.cache_nodes[0].address
}

output "ecs_cluster_name" {
  value = aws_ecs_cluster.main.name
}
