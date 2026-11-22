variable "schedule_expression" {
  description = "Expresion de EventBridge Scheduler para la ingesta (hora local de schedule_timezone)"
  type        = string
  default     = "cron(0 1 * * ? *)"
}

variable "schedule_timezone" {
  description = "Zona horaria del schedule de la ingesta"
  type        = string
  default     = "America/Santiago"
}
