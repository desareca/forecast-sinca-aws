data "aws_iam_policy_document" "campaign_assume" {
  statement {
    actions = ["sts:AssumeRole"]

    principals {
      type        = "Service"
      identifiers = ["states.amazonaws.com"]
    }
  }
}

resource "aws_iam_role" "campaign" {
  name               = "sinca-campaign"
  assume_role_policy = data.aws_iam_policy_document.campaign_assume.json
}

data "aws_iam_policy_document" "campaign" {
  statement {
    sid = "GestionarTrainingJobs"

    actions = [
      "sagemaker:CreateTrainingJob",
      "sagemaker:DescribeTrainingJob",
      "sagemaker:StopTrainingJob",
    ]
    resources = ["arn:aws:sagemaker:${data.aws_region.current.region}:${data.aws_caller_identity.current.account_id}:training-job/sinca-*"]
  }

  statement {
    sid = "EtiquetarTrainingJobs"

    actions = [
      "sagemaker:AddTags",
      "sagemaker:ListTags",
    ]
    resources = ["arn:aws:sagemaker:${data.aws_region.current.region}:${data.aws_caller_identity.current.account_id}:training-job/sinca-*"]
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
    sid = "EventosTrainingJobs"

    actions = [
      "events:DescribeRule",
      "events:PutRule",
      "events:PutTargets",
    ]
    resources = ["arn:aws:events:${data.aws_region.current.region}:${data.aws_caller_identity.current.account_id}:rule/StepFunctionsGetEventsForSageMakerTrainingJobsRule"]
  }

  statement {
    sid       = "EscribirResumen"
    actions   = ["s3:PutObject"]
    resources = ["arn:aws:s3:::${aws_s3_bucket.data.id}/training/*/resumen.json"]
  }
}

resource "aws_iam_role_policy" "campaign" {
  name   = "sinca-campaign"
  role   = aws_iam_role.campaign.id
  policy = data.aws_iam_policy_document.campaign.json
}

resource "aws_sfn_state_machine" "campaign" {
  name     = "sinca-campaign"
  type     = "STANDARD"
  role_arn = aws_iam_role.campaign.arn

  definition = templatefile("${path.module}/sfn/campaign.asl.json.tftpl", {
    bucket            = aws_s3_bucket.data.id
    ecr_train_url     = aws_ecr_repository.train.repository_url
    training_role_arn = aws_iam_role.training.arn
  })
}

resource "aws_cloudwatch_log_group" "training_jobs" {
  name              = "/aws/sagemaker/TrainingJobs"
  retention_in_days = 30
}
