terraform {
  backend "s3" {
    bucket       = "desareca-tfstate"
    key          = "forecast-sinca-aws/terraform.tfstate"
    region       = "us-east-1"
    profile      = "desareca_dev"
    encrypt      = true
    use_lockfile = true
  }
}
