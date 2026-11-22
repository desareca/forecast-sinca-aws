# Roles de la tarea de ingesta.
# - Rol de tarea: lo usa el contenedor. S3 acotado a raw/, validated/ y
#   quarantine/ de sinca-data. SINCA / Open-Meteo / Nager.Date son HTTP publico.
# - Rol de ejecucion: lo usa el agente ECS. Pull de la imagen y logs.
# Sin DeleteObject, sin managed policies amplias.

data "aws_iam_policy_document" "ecs_tasks_assume" {
  statement {
    actions = ["sts:AssumeRole"]

    principals {
      type        = "Service"
      identifiers = ["ecs-tasks.amazonaws.com"]
    }
  }
}

resource "aws_iam_role" "scraper_task" {
  name               = "sinca-scraper-task-role"
  assume_role_policy = data.aws_iam_policy_document.ecs_tasks_assume.json
}

data "aws_iam_policy_document" "scraper_task" {
  statement {
    sid = "LeerEscribirDatos"

    actions = [
      "s3:GetObject",
      "s3:PutObject",
    ]
    resources = [
      "${aws_s3_bucket.data.arn}/raw/*",
      "${aws_s3_bucket.data.arn}/validated/*",
      "${aws_s3_bucket.data.arn}/quarantine/*",
    ]
  }

  statement {
    sid       = "ListarPrefijos"
    actions   = ["s3:ListBucket"]
    resources = [aws_s3_bucket.data.arn]

    condition {
      test     = "StringLike"
      variable = "s3:prefix"
      values = [
        "raw/*",
        "validated/*",
        "quarantine/*",
      ]
    }
  }
}

resource "aws_iam_role_policy" "scraper_task" {
  name   = "sinca-scraper-task"
  role   = aws_iam_role.scraper_task.id
  policy = data.aws_iam_policy_document.scraper_task.json
}

resource "aws_iam_role" "scraper_execution" {
  name               = "sinca-scraper-execution-role"
  assume_role_policy = data.aws_iam_policy_document.ecs_tasks_assume.json
}

data "aws_iam_policy_document" "scraper_execution" {
  statement {
    sid       = "AuthEcr"
    actions   = ["ecr:GetAuthorizationToken"]
    resources = ["*"]
  }

  statement {
    sid = "BajarImagen"

    actions = [
      "ecr:BatchCheckLayerAvailability",
      "ecr:BatchGetImage",
      "ecr:GetDownloadUrlForLayer",
    ]
    resources = [aws_ecr_repository.scraper.arn]
  }

  statement {
    sid = "LogsIngesta"

    actions = [
      "logs:CreateLogStream",
      "logs:PutLogEvents",
    ]
    resources = ["${aws_cloudwatch_log_group.scraper.arn}:*"]
  }
}

resource "aws_iam_role_policy" "scraper_execution" {
  name   = "sinca-scraper-execution"
  role   = aws_iam_role.scraper_execution.id
  policy = data.aws_iam_policy_document.scraper_execution.json
}
