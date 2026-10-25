# Uses the account's default VPC and its subnets instead of creating a new
# VPC, to avoid NAT gateway costs. ECS tasks run in these subnets with public
# IPs assigned directly (no NAT needed for outbound access).
data "aws_vpc" "default" {
  default = true
}

data "aws_subnets" "default" {
  filter {
    name   = "vpc-id"
    values = [data.aws_vpc.default.id]
  }
}
