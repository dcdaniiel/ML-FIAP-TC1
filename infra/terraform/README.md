# Infraestrutura AWS com Terraform (ECS Fargate + ECR + ALB + CloudWatch + OIDC)

Provisiona toda a infraestrutura de produção da **Churn API** na AWS seguindo boas práticas de segurança, menor privilégio e custo controlado.

## Arquitetura provisionada

- **Rede ([network.tf](network.tf)):** VPC dedicada em 2 AZs, subnets públicas (ALB) e privadas (opcional com `enable_nat_gateway = true`), Security Groups isolados (tasks Fargate aceitam tráfego **somente** do ALB na porta `8000`).
- **Registry ([ecr.tf](ecr.tf)):** Amazon ECR privado com tags **imutáveis**, `scan_on_push = true`, criptografia AES256 e política de ciclo de vida (expira *untagged* após 7 dias e mantém as 10 imagens mais recentes).
- **Compute ([ecs.tf](ecs.tf)):** Amazon ECS Fargate (`Container Insights` ativo), Application Load Balancer com healthcheck em `/health`, *deployment circuit breaker* com rollback automático e Auto Scaling por CPU (70%).
- **IAM ([iam.tf](iam.tf)):** 3 roles de menor privilégio com proteção contra *confused deputy* (`aws:SourceAccount` + `aws:SourceArn`), `iam:PassRole` restrito às roles do ECS e federação **OIDC para GitHub Actions** (zero chaves AWS estáticas).
- **Monitoramento ([monitoring.tf](monitoring.tf)):** CloudWatch Log Group (logs JSON da API) + 3 alarmes (`HTTP 5xx`, latência **p95 > 250ms** e CPU > 85%).

## Como provisionar

```bash
cd infra/terraform
cp terraform.tfvars.example terraform.tfvars

terraform init
terraform fmt -check
terraform validate
terraform plan -out=tfplan
terraform apply tfplan
```

## Conectar ao CD do GitHub Actions (OIDC)

Após `terraform apply`, copie os outputs gerados e cadastre em **GitHub → Settings → Secrets and variables → Actions → Variables**:

| Variável GitHub | Valor (output do Terraform) |
| --- | --- |
| `AWS_REGION` | `us-east-1` (ou a região escolhida) |
| `AWS_DEPLOY_ROLE_ARN` | `github_deploy_role_arn` |
| `ECR_REPOSITORY` | `churn-api-prod` |
| `ECS_CLUSTER` | `ecs_cluster_name` |
| `ECS_SERVICE` | `ecs_service_name` |
| `ECS_TASK_DEFINITION` | `ecs_task_family` |
| `API_BASE_URL` | `api_url` |

## Destruir o ambiente (evitar custos)

```bash
cd infra/terraform
terraform destroy
```
