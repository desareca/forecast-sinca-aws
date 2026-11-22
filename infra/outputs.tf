output "data_bucket_name" {
  value = aws_s3_bucket.data.id
}

output "ecr_scraper_url" {
  value = aws_ecr_repository.scraper.repository_url
}

output "ecr_train_url" {
  value = aws_ecr_repository.train.repository_url
}

output "training_role_arn" {
  value = aws_iam_role.training.arn
}

output "local_user_name" {
  value = aws_iam_user.local.name
}

output "scraper_cluster_name" {
  value = aws_ecs_cluster.scraper.name
}

output "scraper_subnet_ids" {
  value = data.aws_subnets.default.ids
}

output "scraper_security_group_id" {
  value = aws_security_group.scraper.id
}

output "scraper_dlq_url" {
  value = aws_sqs_queue.scraper_dlq.url
}
