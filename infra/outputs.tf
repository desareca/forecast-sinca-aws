output "data_bucket_name" {
  value = aws_s3_bucket.data.id
}

output "ecr_scraper_url" {
  value = aws_ecr_repository.scraper.repository_url
}

output "ecr_train_url" {
  value = aws_ecr_repository.train.repository_url
}
