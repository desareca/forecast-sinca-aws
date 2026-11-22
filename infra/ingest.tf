# Cluster, task definition y log group de la ingesta (SINCA + Open-Meteo + feriados).
# Sin servicio ECS: la tarea se lanza por el schedule o a mano con run-task.

data "aws_vpc" "default" {
  default = true
}

data "aws_subnets" "default" {
  filter {
    name   = "vpc-id"
    values = [data.aws_vpc.default.id]
  }
}

resource "aws_ecs_cluster" "scraper" {
  name = "sinca-scraper"
}

resource "aws_cloudwatch_log_group" "scraper" {
  name              = "/ecs/sinca-scraper"
  retention_in_days = 14
}

# La tarea solo necesita salida a internet (SINCA / Open-Meteo / Nager.Date) y
# a S3/ECR/CloudWatch. Sin ingress.
resource "aws_security_group" "scraper" {
  name        = "sinca-scraper"
  description = "Egress de la ingesta (sin ingress)"
  vpc_id      = data.aws_vpc.default.id

  egress {
    description = "Salida a SINCA / Open-Meteo / Nager.Date / S3 / ECR / CloudWatch"
    from_port   = 0
    to_port     = 0
    protocol    = "-1"
    cidr_blocks = ["0.0.0.0/0"]
  }
}

resource "aws_ecs_task_definition" "scraper" {
  family                   = "sinca-scraper"
  requires_compatibilities = ["FARGATE"]
  network_mode             = "awsvpc"
  cpu                      = 512
  memory                   = 1024
  execution_role_arn       = aws_iam_role.scraper_execution.arn
  task_role_arn            = aws_iam_role.scraper_task.arn

  container_definitions = jsonencode([
    {
      name      = "scraper"
      image     = "${aws_ecr_repository.scraper.repository_url}:latest"
      essential = true
      environment = [
        { name = "INGEST_OUT", value = "s3://${aws_s3_bucket.data.id}" },
        { name = "AWS_DEFAULT_REGION", value = data.aws_region.current.region },
      ]
      logConfiguration = {
        logDriver = "awslogs"
        options = {
          "awslogs-group"         = aws_cloudwatch_log_group.scraper.name
          "awslogs-region"        = data.aws_region.current.region
          "awslogs-stream-prefix" = "scraper"
        }
      }
    }
  ])
}
