resource "aws_iam_user" "local" {
  name = "sinca-local"
}

data "aws_iam_policy_document" "local" {
  statement {
    sid = "LeerEscribirDatos"

    actions = [
      "s3:GetObject",
      "s3:PutObject",
    ]
    resources = ["arn:aws:s3:::${aws_s3_bucket.data.id}/*"]
  }

  statement {
    sid       = "ListarDatos"
    actions   = ["s3:ListBucket"]
    resources = [aws_s3_bucket.data.arn]
  }

  statement {
    sid = "ConsultarTrainingJobs"

    actions = [
      "sagemaker:DescribeTrainingJob",
      "sagemaker:StopTrainingJob",
    ]
    resources = ["arn:aws:sagemaker:${data.aws_region.current.region}:${data.aws_caller_identity.current.account_id}:training-job/sinca-*"]
  }

  statement {
    sid       = "ListarTrainingJobs"
    actions   = ["sagemaker:ListTrainingJobs"]
    resources = ["*"]
  }

  statement {
    sid     = "IniciarCampana"
    actions = ["states:StartExecution"]
    resources = [
      aws_sfn_state_machine.campaign.arn,
      aws_sfn_state_machine.lote.arn,
    ]
  }

  statement {
    sid     = "ConsultarCampana"
    actions = ["states:DescribeExecution"]
    resources = [
      "arn:aws:states:${data.aws_region.current.region}:${data.aws_caller_identity.current.account_id}:execution:sinca-campaign:*",
      "arn:aws:states:${data.aws_region.current.region}:${data.aws_caller_identity.current.account_id}:execution:sinca-lote:*",
    ]
  }

  statement {
    sid     = "DetenerEjecuciones"
    actions = ["states:StopExecution"]
    resources = [
      "arn:aws:states:${data.aws_region.current.region}:${data.aws_caller_identity.current.account_id}:execution:sinca-campaign:*",
      "arn:aws:states:${data.aws_region.current.region}:${data.aws_caller_identity.current.account_id}:execution:sinca-lote:*",
    ]
  }

  statement {
    sid = "LeerLogsTraining"

    actions = [
      "logs:GetLogEvents",
      "logs:DescribeLogStreams",
    ]
    resources = ["arn:aws:logs:${data.aws_region.current.region}:${data.aws_caller_identity.current.account_id}:log-group:/aws/sagemaker/TrainingJobs:*"]
  }

  statement {
    sid       = "AuthEcr"
    actions   = ["ecr:GetAuthorizationToken"]
    resources = ["*"]
  }

  statement {
    sid = "PushEcrTrain"

    actions = [
      "ecr:BatchCheckLayerAvailability",
      "ecr:BatchGetImage",
      "ecr:InitiateLayerUpload",
      "ecr:UploadLayerPart",
      "ecr:CompleteLayerUpload",
      "ecr:PutImage",
    ]
    resources = [aws_ecr_repository.train.arn]
  }
}

resource "aws_iam_user_policy" "local" {
  name   = "sinca-local"
  user   = aws_iam_user.local.name
  policy = data.aws_iam_policy_document.local.json
}
