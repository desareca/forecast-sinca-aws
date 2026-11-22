data "aws_iam_policy_document" "training_assume" {
  statement {
    actions = ["sts:AssumeRole"]

    principals {
      type        = "Service"
      identifiers = ["sagemaker.amazonaws.com"]
    }
  }
}

resource "aws_iam_role" "training" {
  name               = "sinca-training"
  assume_role_policy = data.aws_iam_policy_document.training_assume.json
}

data "aws_iam_policy_document" "training" {
  statement {
    sid = "LeerValidados"

    actions   = ["s3:GetObject"]
    resources = ["arn:aws:s3:::${aws_s3_bucket.data.id}/validated/*"]
  }

  statement {
    sid = "LeerEscribirEntrenamiento"

    actions = [
      "s3:GetObject",
      "s3:PutObject",
    ]
    resources = ["arn:aws:s3:::${aws_s3_bucket.data.id}/training/*"]
  }

  statement {
    sid       = "ListarPrefijos"
    actions   = ["s3:ListBucket"]
    resources = [aws_s3_bucket.data.arn]

    condition {
      test     = "StringLike"
      variable = "s3:prefix"
      values = [
        "validated/*",
        "training/*",
      ]
    }
  }

  statement {
    sid       = "AuthEcr"
    actions   = ["ecr:GetAuthorizationToken"]
    resources = ["*"]
  }

  statement {
    sid = "BajarImagenEntrenamiento"

    actions = [
      "ecr:BatchCheckLayerAvailability",
      "ecr:BatchGetImage",
      "ecr:GetDownloadUrlForLayer",
    ]
    resources = [aws_ecr_repository.train.arn]
  }

  statement {
    sid = "LogsEntrenamiento"

    actions = [
      "logs:CreateLogGroup",
      "logs:CreateLogStream",
      "logs:PutLogEvents",
    ]
    resources = ["arn:aws:logs:${data.aws_region.current.region}:${data.aws_caller_identity.current.account_id}:log-group:/aws/sagemaker/*:*"]
  }

  statement {
    sid       = "MetricasEntrenamiento"
    actions   = ["cloudwatch:PutMetricData"]
    resources = ["*"]
  }
}

resource "aws_iam_role_policy" "training" {
  name   = "sinca-training"
  role   = aws_iam_role.training.id
  policy = data.aws_iam_policy_document.training.json
}
