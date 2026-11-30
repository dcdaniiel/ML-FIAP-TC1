output "api_url" {
  description = "URL base HTTP do Application Load Balancer da Churn API."
  value       = "http://${aws_lb.api.dns_name}"
}

output "swagger_url" {
  description = "Endereço da documentação interativa Swagger UI."
  value       = "http://${aws_lb.api.dns_name}/docs"
}

output "ecr_repository_url" {
  description = "URL do repositório Amazon ECR para push de imagens."
  value       = aws_ecr_repository.api.repository_url
}

output "ecs_cluster_name" {
  description = "Nome do cluster Amazon ECS."
  value       = aws_ecs_cluster.main.name
}

output "ecs_service_name" {
  description = "Nome do serviço Amazon ECS Fargate."
  value       = aws_ecs_service.api.name
}

output "ecs_task_family" {
  description = "Família da Task Definition do ECS."
  value       = aws_ecs_task_definition.api.family
}

output "github_deploy_role_arn" {
  description = "ARN da IAM Role OIDC para configurar em vars.AWS_DEPLOY_ROLE_ARN no GitHub."
  value       = aws_iam_role.github_deploy.arn
}

output "cloudwatch_log_group" {
  description = "Log Group no CloudWatch Logs onde chegam os logs JSON da API."
  value       = aws_cloudwatch_log_group.api.name
}
