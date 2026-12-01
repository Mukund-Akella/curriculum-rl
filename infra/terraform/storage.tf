# Shared storage for /app/models, mirroring the models_data volume that
# docker-compose.yml mounts into both the backend and celery containers
# locally — Fargate has no local persistent disk, so both ECS services
# mount this EFS filesystem at the same path instead.

resource "aws_efs_file_system" "models" {
  creation_token = "${var.project_name}-models"
  encrypted      = true

  tags = {
    Name = "${var.project_name}-models"
  }
}

resource "aws_efs_mount_target" "models" {
  for_each        = toset(data.aws_subnets.default.ids)
  file_system_id  = aws_efs_file_system.models.id
  subnet_id       = each.value
  security_groups = [aws_security_group.efs.id]
}
