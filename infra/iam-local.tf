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
    sid = "GestionarTrainingJobs"

    actions = [
      "sagemaker:CreateTrainingJob",
      "sagemaker:DescribeTrainingJob",
      "sagemaker:StopTrainingJob",
      "sagemaker:AddTags",
    ]
    resources = ["arn:aws:sagemaker:${data.aws_region.current.region}:${data.aws_caller_identity.current.account_id}:training-job/sinca-*"]
  }

  statement {
    sid       = "ListarTrainingJobs"
    actions   = ["sagemaker:ListTrainingJobs"]
    resources = ["*"]
  }

  statement {
    sid       = "PasarRolTraining"
    actions   = ["iam:PassRole"]
    resources = [aws_iam_role.training.arn]

    condition {
      test     = "StringEquals"
      variable = "iam:PassedToService"
      values   = ["sagemaker.amazonaws.com"]
    }
  }

  statement {
    sid = "LeerLogsTraining"

    actions = [
      "logs:GetLogEvents",
      "logs:DescribeLogStreams",
    ]
    resources = ["arn:aws:logs:${data.aws_region.current.region}:${data.aws_caller_identity.current.account_id}:log-group:/aws/sagemaker/TrainingJobs:*"]
  }
}

resource "aws_iam_user_policy" "local" {
  name   = "sinca-local"
  user   = aws_iam_user.local.name
  policy = data.aws_iam_policy_document.local.json
}
