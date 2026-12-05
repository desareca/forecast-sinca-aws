data "aws_iam_policy_document" "lote_assume" {
  statement {
    actions = ["sts:AssumeRole"]

    principals {
      type        = "Service"
      identifiers = ["states.amazonaws.com"]
    }
  }
}

resource "aws_iam_role" "lote" {
  name               = "sinca-lote"
  assume_role_policy = data.aws_iam_policy_document.lote_assume.json
}

data "aws_iam_policy_document" "lote" {
  statement {
    sid       = "IniciarCampanas"
    actions   = ["states:StartExecution"]
    resources = [aws_sfn_state_machine.campaign.arn]
  }

  statement {
    sid = "ConsultarYDetenerCampanas"

    actions = [
      "states:DescribeExecution",
      "states:StopExecution",
    ]
    resources = ["arn:aws:states:${data.aws_region.current.region}:${data.aws_caller_identity.current.account_id}:execution:sinca-campaign:*"]
  }

  statement {
    sid = "EventosEjecuciones"

    actions = [
      "events:DescribeRule",
      "events:PutRule",
      "events:PutTargets",
    ]
    resources = ["arn:aws:events:${data.aws_region.current.region}:${data.aws_caller_identity.current.account_id}:rule/StepFunctionsGetEventsForStepFunctionsExecutionRule"]
  }

  statement {
    sid       = "EscribirResumenLote"
    actions   = ["s3:PutObject"]
    resources = ["arn:aws:s3:::${aws_s3_bucket.data.id}/lotes/*/resumen.json"]
  }
}

resource "aws_iam_role_policy" "lote" {
  name   = "sinca-lote"
  role   = aws_iam_role.lote.id
  policy = data.aws_iam_policy_document.lote.json
}

resource "aws_sfn_state_machine" "lote" {
  name     = "sinca-lote"
  type     = "STANDARD"
  role_arn = aws_iam_role.lote.arn

  definition = templatefile("${path.module}/sfn/lote.asl.json.tftpl", {
    bucket                     = aws_s3_bucket.data.id
    campaign_state_machine_arn = aws_sfn_state_machine.campaign.arn
  })
}
