# Arquitetura AWS, recursos provisionados e fluxo CI/CD

Este documento detalha a arquitetura de produção na **AWS** definida como código (IaC) em `infra/terraform/` e integrada aos pipelines de **CI/CD** em `.github/workflows/`.

---

## 1. Visão geral da arquitetura na AWS

```mermaid
flowchart TB
    subgraph Dev["Desenvolvimento e CI/CD (GitHub)"]
        GH["GitHub Repository<br/>main / Pull Requests"]
        CI["GitHub Actions: CI<br/>Ruff + Pytest + Docker Smoke + Terraform Validate"]
        CD["GitHub Actions: CD<br/>OIDC sem chaves estáticas"]
        GH --> CI
        GH -->|push main| CD
    end

    subgraph AWS["Conta AWS (us-east-1 — VPC 10.0.0.0/16 em 2 AZs)"]
        OIDC["IAM OIDC Provider +<br/>GitHub Deploy Role"]
        ECR["Amazon ECR<br/>Tags imutáveis + Scan on Push + Lifecycle"]

        subgraph Net["VPC Isolada"]
            IGW["Internet Gateway"]
            ALB["Application Load Balancer<br/>HTTP :80 (SG público)"]
            subgraph ECS["Amazon ECS Cluster (Container Insights)"]
                T1["Fargate Task 1<br/>FastAPI :8000 (SG só aceita ALB)"]
                T2["Fargate Task 2..4<br/>Auto Scaling CPU 70%"]
            end
        end

        CWLogs["CloudWatch Logs<br/>/ecs/churn-api-prod (JSON)"]
        CWAlarms["CloudWatch Alarms<br/>5xx | p95 > 250ms | CPU > 85%"]
    end

    User["Cliente / CRM / Swagger"] -->|HTTP :80| IGW --> ALB
    ALB -->|:8000 /health /predict| T1
    ALB -->|:8000| T2
    CD -->|AssumeRoleWithWebIdentity| OIDC
    CD -->|docker push SHA| ECR
    CD -->|UpdateService| ECS
    T1 -.->|pull imagem| ECR
    T1 -->|awslogs JSON| CWLogs
    ALB --> CWAlarms
    ECS --> CWAlarms
```

**Por que Amazon ECS Fargate (em vez de EC2 ou App Runner)?**
- **Sem gestão de servidores:** Fargate executa containers *serverless* sem precisar manter instâncias EC2, patches de SO ou AMI.
- **Ciclo de vida suportado:** o AWS App Runner foi descontinuado em abril de 2026; **ECS Fargate + ALB** é o padrão maduro, portátil e recomendado para APIs conteinerizadas na AWS.
- **Resiliência nativa:** *deployment circuit breaker* com rollback automático caso uma nova versão falhe no `/health`.

---

## 2. Inventário completo de recursos AWS (Terraform)

Todos os recursos recebem `default_tags` (`Project`, `Environment`, `ManagedBy = "terraform"`) via `infra/terraform/versions.tf`.

### 2.1 Rede e Isolamento (`infra/terraform/network.tf`)

| Recurso Terraform | Serviço AWS | Função e configuração |
| --- | --- | --- |
| `aws_vpc.main` | Amazon VPC | VPC dedicada `10.0.0.0/16` com DNS habilitado |
| `aws_internet_gateway.main` | Internet Gateway | Saída e entrada pública controlada para as subnets públicas |
| `aws_subnet.public` *(×2)* | Subnets Públicas | 2 Zonas de Disponibilidade (alta disponibilidade do ALB) |
| `aws_subnet.private` *(×2)* | Subnets Privadas | 2 AZs prontas para isolar tasks Fargate quando `enable_nat_gateway = true` |
| `aws_eip.nat` + `aws_nat_gateway.main` *(condicional)* | NAT Gateway | Criado apenas se `enable_nat_gateway = true` (controle de custos em laboratório) |
| `aws_route_table.public` / `private` | Route Tables | Roteamento separado por camada pública e privada |
| `aws_security_group.alb` | Security Group (ALB) | Permite entrada HTTP (`80`) da internet e saída para os targets |
| `aws_security_group.ecs_tasks` | Security Group (ECS) | **Isolamento estrito:** entrada na porta `8000` **somente** a partir do `aws_security_group.alb`; saída apenas HTTPS (`443`) para ECR e CloudWatch |

### 2.2 Registry de Imagens (`infra/terraform/ecr.tf`)

| Recurso Terraform | Serviço AWS | Função e configuração |
| --- | --- | --- |
| `aws_ecr_repository.api` | Amazon ECR | Repositório privado com `image_tag_mutability = "IMMUTABLE"`, `scan_on_push = true` e criptografia `AES256` |
| `aws_ecr_lifecycle_policy.api` | ECR Lifecycle Policy | Expira imagens *untagged* após 7 dias e mantém apenas as 10 imagens mais recentes |

### 2.3 Identidade e Segurança — Menor Privilégio (`infra/terraform/iam.tf`)

| Recurso Terraform | Papel | Práticas de segurança aplicadas |
| --- | --- | --- |
| `aws_iam_role.ecs_execution` | **ECS Task Execution Role** | Trust policy com proteção *confused deputy* (`aws:SourceAccount` + `aws:SourceArn`); pull restrito ao ARN exato do ECR e escrita restrita ao ARN exato do CloudWatch Log Group |
| `aws_iam_role.ecs_task` | **ECS Task Role** | Role de runtime mínima sem permissões administrativas (a API serve `models/model.joblib` local do container) |
| `aws_iam_openid_connect_provider.github` | **GitHub OIDC Provider** | Federação OIDC (`token.actions.githubusercontent.com`) — elimina chaves `AWS_ACCESS_KEY_ID` / `AWS_SECRET_ACCESS_KEY` no GitHub |
| `aws_iam_role.github_deploy` | **GitHub Deploy Role** | Restrita à branch `main` (`repo:dcdaniiel/ML-FIAP-TC1:ref:refs/heads/main`); `iam:PassRole` limitado **apenas** às 2 roles do ECS com `iam:PassedToService = ecs-tasks.amazonaws.com` |

### 2.4 Compute, Balanceamento e Auto Scaling (`infra/terraform/ecs.tf`)

| Recurso Terraform | Serviço AWS | Função e configuração |
| --- | --- | --- |
| `aws_cloudwatch_log_group.api` | CloudWatch Logs | Log Group `/ecs/churn-api-prod` com retenção de 30 dias recebendo os logs JSON estruturados da API |
| `aws_ecs_cluster.main` | Amazon ECS | Cluster com **Container Insights** habilitado |
| `aws_lb.api` + `aws_lb_target_group.api` + `aws_lb_listener.http` | Application Load Balancer | Distribui tráfego entre tasks, descarta headers inválidos (`drop_invalid_header_fields = true`) e valida saúde em `GET /health` (`HTTP 200`, `deregistration_delay = 30s`) |
| `aws_ecs_task_definition.api` | ECS Task Definition | Fargate `LINUX/X86_64` (`512` vCPU / `1024 MiB`), porta `8000`, `healthCheck` interno, driver `awslogs` e imagem imutável do ECR |
| `aws_ecs_service.api` | ECS Service | `deployment_minimum_healthy_percent = 100`, `deployment_circuit_breaker` com **rollback automático** e `enable_execute_command = false` |
| `aws_appautoscaling_target.ecs` + `aws_appautoscaling_policy.ecs_cpu` | Application Auto Scaling | Escala horizontalmente entre `min_capacity = 1` e `max_capacity = 4` mantendo uso médio de CPU em **70%** |

### 2.5 Monitoramento e Alarmes (`infra/terraform/monitoring.tf`)

| Alarme CloudWatch | Métrica / Namespace | Condição | Objetivo operacional |
| --- | --- | --- | --- |
| `churn-api-prod-alb-5xx-high` | `HTTPCode_Target_5XX_Count` (`AWS/ApplicationELB`) | Soma > 5 em 5 min | Detectar falhas internas da aplicação ou modelo indisponível (`503`) |
| `churn-api-prod-alb-latency-p95-high` | `TargetResponseTime` (`AWS/ApplicationELB`) | **p95 > 250ms** por 2 min | Garantir SLA de latência na cauda |
| `churn-api-prod-ecs-cpu-high` | `CPUUtilization` (`AWS/ECS`) | Média > 85% por 5 min | Sinalizar saturação de compute antes de degradação |

---

## 3. Fluxo de CI/CD (`.github/workflows/`)

```mermaid
flowchart LR
    PR["Pull Request / Push"] --> J1["CI: lint-and-tests<br/>Ruff + Pytest (27 testes)"]
    J1 --> J2["CI: docker-smoke-test<br/>Build + /health, /predict, /metrics"]
    PR --> J3["CI: terraform-validate<br/>fmt -check + init + validate"]
    J2 -->|merge em main| CD1["CD: OIDC AssumeRole<br/>(sem chaves estáticas)"]
    CD1 --> CD2["Build e Push ECR<br/>tag imutável = git SHA"]
    CD2 --> CD3["ECS Deploy<br/>wait-for-service-stability"]
    CD3 --> CD4["Smoke test pós-deploy<br/>GET /health"]
```

- **CI ([.github/workflows/ci.yml](../.github/workflows/ci.yml)):** `permissions: contents: read`, cancelamento automático de execuções obsoletas no mesmo branch (`concurrency`), validação de código, testes, container real e Terraform.
- **CD ([.github/workflows/cd-aws.yml](../.github/workflows/cd-aws.yml)):** `permissions: id-token: write`, `environment: production`, `cancel-in-progress: false` (nunca interrompe um deploy em andamento) e ativação condicional (`if: vars.AWS_DEPLOY_ROLE_ARN != ''`) para não quebrar antes da conta AWS ser configurada.

---

## 4. Controle de custos (FinOps) e operação

| Decisão | Impacto de custo | Quando ativar / ajustar |
| --- | --- | --- |
| `enable_nat_gateway = false` *(padrão)* | Evita ~US$ 32/mês de NAT Gateway fixo em ambiente de estudo/demo | Mudar para `true` em produção corporativa para rodar tasks sem IP público |
| `task_cpu = 512`, `task_memory = 1024`, `desired_count = 1` | Dimensionamento enxuto para inferência Scikit-Learn (~20ms/req) | Aumentar `min_capacity = 2` para alta disponibilidade ativa em 2 AZs |
| `aws_ecr_lifecycle_policy` (10 imagens) + CloudWatch 30 dias | Impede crescimento indefinido de armazenamento | Ajustar retenção conforme política de auditoria |
| `terraform destroy` após demonstração | Zera custos recorrentes de ALB + Fargate | Executar ao encerrar testes na AWS |

Para o passo a passo de execução (`terraform init/plan/apply/destroy`) e lista de variáveis do GitHub Actions, consulte [infra/terraform/README.md](../infra/terraform/README.md).
