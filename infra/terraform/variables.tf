variable "project_name" {
  description = "Nome base usado como prefixo dos recursos AWS."
  type        = string
  default     = "churn-api"
}

variable "environment" {
  description = "Ambiente de deploy (dev, staging ou prod)."
  type        = string
  default     = "prod"

  validation {
    condition     = contains(["dev", "staging", "prod"], var.environment)
    error_message = "environment deve ser dev, staging ou prod."
  }
}

variable "aws_region" {
  description = "Região AWS onde a infraestrutura será provisionada."
  type        = string
  default     = "us-east-1"
}

variable "vpc_cidr" {
  description = "Bloco CIDR da VPC dedicada."
  type        = string
  default     = "10.0.0.0/16"
}

variable "enable_nat_gateway" {
  description = "Quando true, executa tasks ECS em subnets privadas com NAT Gateway (recomendado em produção corporativa; false economiza custo em laboratório)."
  type        = bool
  default     = false
}

variable "container_image_tag" {
  description = "Tag imutável da imagem Docker publicada no ECR (ex.: commit SHA)."
  type        = string
  default     = "initial"
}

variable "container_port" {
  description = "Porta HTTP exposta pelo container FastAPI."
  type        = number
  default     = 8000
}

variable "task_cpu" {
  description = "vCPU da task Fargate (256, 512, 1024...)."
  type        = number
  default     = 512
}

variable "task_memory" {
  description = "Memória em MiB da task Fargate (1024, 2048...)."
  type        = number
  default     = 1024
}

variable "desired_count" {
  description = "Número inicial de réplicas da API no ECS Service."
  type        = number
  default     = 1
}

variable "min_capacity" {
  description = "Mínimo de réplicas no Auto Scaling."
  type        = number
  default     = 1
}

variable "max_capacity" {
  description = "Máximo de réplicas no Auto Scaling."
  type        = number
  default     = 4
}

variable "log_retention_days" {
  description = "Retenção em dias dos logs JSON no CloudWatch Logs."
  type        = number
  default     = 30
}

variable "github_repository" {
  description = "Repositório GitHub (owner/repo) autorizado a fazer deploy via OIDC."
  type        = string
  default     = "dcdaniiel/ML-FIAP-TC1"
}

variable "create_github_oidc_provider" {
  description = "Cria o provedor OIDC do GitHub na conta AWS (desative se a conta já possuir um)."
  type        = bool
  default     = true
}
