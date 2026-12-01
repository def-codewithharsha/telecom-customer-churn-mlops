# Telecom Customer Churn MLOps

A portfolio MLOps project for training and serving a telecom customer churn classifier. It includes DVC data and pipeline versioning, data validation, feature engineering, model comparison and evaluation, MLflow tracking, a FastAPI prediction API, Docker packaging, GitHub Actions CI, and a gated AWS ECS deployment workflow.

> **Status:** Production-oriented learning project, not a live customer service. DVC tracks local data/model versions and a reproducible training pipeline, but its shared S3 remote is not configured. The AWS deployment workflow is present, but AWS infrastructure and deployment settings are not provisioned here. See [Current scope and production gaps](#current-scope-and-production-gaps).

New to the codebase? Start with the [beginner's step-by-step project guide](PROJECT_BUILD_GUIDE.md).

## Repository layout

```text
configs/                     Local and container configuration profiles
data/raw/                    Local training CSV; DVC pointer is committed
models/                      Generated model and metadata in DVC cache
reports/                     Compact metrics JSON, tracked by Git
dvc.yaml / dvc.lock          Reproducible training and metrics stages
.dvc/                        DVC project config and local cache settings
src/telecom_churn/           Application, training, features, evaluation, API and metrics
tests/                       Unit and API tests
observability/               Prometheus config/alerts and Grafana dashboard provisioning
scripts/                     CI data, DVC runner, and DVC metric export
.github/workflows/ci.yml     Lint, tests, training, and Docker smoke checks
.github/workflows/deploy.yml Gated OIDC-based ECR and ECS deployment
ecs/task-definition.json     ECS Fargate task definition template
Dockerfile                   API container definition
compose.observability.yaml   Local API + Prometheus + Grafana stack
PROJECT_BUILD_GUIDE.md       Beginner-friendly project walkthrough
```

## Requirements

- Python 3.11 or 3.12
- Git
- Optional: Docker, to build and run the API container

## Setup

In PowerShell, from the repository root, create and activate the Conda environment, then install the project and development dependencies:

```powershell
conda create -n churn_mlops python=3.11 -y
conda activate churn_mlops
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

The `dev` extra installs the runtime/model backends, MLflow, DVC with S3 support, pytest, and Ruff. The API/runtime dependencies and supported inference model libraries are in `requirements.txt`; `requirements-training.txt` adds MLflow for training and experiment tracking.

## Prepare data and train

The full training CSV is stored locally at `data/raw/churn.csv`; DVC tracks a small pointer file (`data/raw/churn.csv.dvc`) in Git while keeping the CSV itself out of Git. The target column is `Churn`. Input feature names and values must match the contract in `src/telecom_churn/schema.py`. A recognized customer ID column is removed before fitting; IDs are not model features. The loader checks required columns, duplicate column names, and missing target values. A fresh clone needs the DVC remote configured and `dvc pull` run to download the real CSV; that remote is not configured until an S3 bucket is selected.

Run training from the project root:

```powershell
$env:TELECOM_CHURN_CONFIG = "configs/dev.yaml"
python -m telecom_churn.train
```

Configuration is selected explicitly with `TELECOM_CHURN_CONFIG`; there is no implicit development fallback. Set it in each PowerShell session where you run training or the local API. ECS uses `configs/prod.yaml`; the Docker image also defaults to this profile.

Training follows this sequence:

1. Split the labeled data into stratified training and holdout partitions.
2. Compare logistic regression, random forest, extra trees, XGBoost, and CatBoost with five-fold stratified cross-validation. Each algorithm is evaluated with the original features and with derived service-count features. CatBoost receives raw categorical columns for native handling; the other candidates use the shared one-hot preprocessing pipeline.
3. Select by mean average precision. If service counts improve the score by less than one standard error, prefer the original feature set to avoid keeping features for a likely noise-level gain.
4. Calibrate the selected model using the configured method (`sigmoid` by default) and training-only cross-validation.
5. Select a decision threshold by maximizing F2 on nested out-of-fold training predictions. F2 weights recall more heavily than precision. This is a project assumption, not a business-approved policy.
6. Evaluate on the holdout and apply the configured PR-AUC quality gates. If a gate fails, training logs the run but does not save a deployable model.

Holdout reporting includes PR-AUC, ROC-AUC, precision, recall, F1, F2, Brier score, log loss, and a probability reliability table. The holdout has already been inspected during project iteration, so treat it as a development set. Use a fresh representative dataset before claiming an independent final performance estimate. The initial quality-gate floors in `configs/dev.yaml` are learning-project settings, not business-approved release limits.

When training passes the gates, it saves `models/churn_model.skops` and `models/churn_model.json`. The metadata records the model version, selected threshold, calibration method, evaluation results, and SHA-256 digests. Set `MODEL_ARTIFACT_SHA256` from a trusted release record so the API checks the expected artifact identity at startup.

By default, MLflow uses a local SQLite database (`mlflow.db`) and local artifact storage. It records candidate metrics, quality-gate results, calibration/threshold settings, dataset metadata, and the model schema. It does not attach raw customer rows as the saved model's input example. Local MLflow storage is useful for learning; a team needs shared durable storage and access controls. To use a tracking server, set `MLFLOW_TRACKING_URI` before training:

```powershell
$env:MLFLOW_TRACKING_URI = "http://localhost:5000"
python -m telecom_churn.train
```

The CSV and model binaries are ignored directly by Git and tracked by DVC. Git tracks DVC pointer/lock files and the compact metrics report. MLflow's local database and artifacts remain ignored. Until a remote is configured, DVC's data and model cache only exists on this machine.

## Reproduce training with DVC

`dvc.yaml` defines two linked stages. The `train` stage depends on the tracked dataset, development config, requirements, and training source code; it saves the model bundle into DVC's local cache. The `report` stage exports a small set of numeric evaluation metrics to `reports/churn_metrics.json`, which DVC can compare across Git revisions.

Run the whole pipeline from the project root:

```powershell
dvc repro
dvc status
dvc metrics show
dvc dag
```

The first `dvc repro` runs training and creates `dvc.lock`. If inputs have not changed, later runs reuse the recorded outputs instead of retraining. To train directly without DVC, continue using `python -m telecom_churn.train`.

The raw CSV and trained models are stored in the local DVC cache until a remote is configured. Before sharing these versions or expecting a fresh clone to restore them, create an S3 bucket and configure a remote with `dvc remote add -d storage s3://your-bucket-name/telecom-churn/dvc`, then upload with `dvc push`. Authenticate with an AWS profile/role; do not store AWS keys in Git. DVC's [official S3 remote guide](https://dvc.org/doc/user-guide/data-management/remote-storage/amazon-s3) documents the setup and required permissions.

## Run the prediction API

Train a model first. Then start the API from the repository root:

```powershell
uvicorn telecom_churn.api:app --app-dir src --host 127.0.0.1 --port 8080
```

Set `$env:TELECOM_CHURN_CONFIG = "configs/dev.yaml"` in that PowerShell session before starting Uvicorn.

The API provides:

- `GET /health` — process liveness
- `GET /ready` — readiness check for a loaded model
- `POST /predict` — one customer prediction
- `GET /metrics` — Prometheus metrics for request traffic, errors, latency, and aggregate prediction outcomes
- `/docs` — interactive OpenAPI documentation

Example PowerShell request (replace values as needed):

```powershell
$body = @{
  features = @{
    gender = "Female"
    SeniorCitizen = 0
    Partner = "Yes"
    Dependents = "No"
    tenure = 12
    PhoneService = "Yes"
    MultipleLines = "No"
    InternetService = "DSL"
    OnlineSecurity = "Yes"
    OnlineBackup = "No"
    DeviceProtection = "No"
    TechSupport = "No"
    StreamingTV = "No"
    StreamingMovies = "No"
    Contract = "One year"
    PaperlessBilling = "Yes"
    PaymentMethod = "Electronic check"
    MonthlyCharges = 65.5
    TotalCharges = 786.0
  }
} | ConvertTo-Json -Depth 5

Invoke-RestMethod -Uri http://127.0.0.1:8080/predict -Method Post -ContentType "application/json" -Body $body
```

The request schema rejects unknown fields and validates categorical values and numeric ranges. The response contains the predicted label, churn probability, threshold, model name, and model version.

## Docker

The Dockerfile packages the API and a trained model artifact, runs the service as UID 10001, and defines a container health check. Since model artifacts are not committed, train first so `models/churn_model.skops` and `models/churn_model.json` exist, then build and run:

```powershell
docker build -t telecom-churn-api:local .
$modelMetadata = Get-Content models/churn_model.json | ConvertFrom-Json
docker run --rm -p 8080:8080 -e "MODEL_ARTIFACT_SHA256=$($modelMetadata.artifact_sha256)" telecom-churn-api:local
```

Check `http://localhost:8080/health` or open `http://localhost:8080/docs`. The digest is included in the metadata and training logs. In production, inject `MODEL_ARTIFACT_SHA256` from a trusted release record or deployment configuration; do not calculate the expected value from the same artifact at container startup. This local example is for development only.

### Local Prometheus and Grafana observability

The API exports request counts, request latency, in-flight requests, loaded model identity, prediction counts, and a bucketed prediction-probability distribution. It does not export customer IDs or raw feature values. The `/metrics` endpoint requires a bearer token. Prometheus scrapes the API every 15 seconds, evaluates starter alerts for an unavailable target, sustained 5xx responses, and high prediction latency, and retains local metrics for 15 days. Grafana provisions a dashboard and Prometheus datasource on startup.

First train a model and build the API image as described above. Copy the local Grafana credential template and the metrics-token file, then edit the Grafana file to use a strong password:

```powershell
Copy-Item .env.observability.example .env.observability
Copy-Item .metrics-token.example .metrics-token
notepad .env.observability
docker compose --env-file .env.observability -f compose.observability.yaml up --build -d
```

Replace the sample Grafana password. Replace the contents of `.metrics-token` with at least 32 random characters; PowerShell can generate and save one with:

```powershell
$metricsToken = [Convert]::ToBase64String([Security.Cryptography.RandomNumberGenerator]::GetBytes(48))
Set-Content -Path .metrics-token -Value $metricsToken -NoNewline -Encoding ascii
```

The API and Prometheus read this same token from a Docker secret file. Keep `.metrics-token` private; Git ignores it.

Open `http://localhost:3000` and sign in with the username and password in `.env.observability`. The API remains at `http://localhost:8080`, Prometheus at `http://localhost:9090`, and Grafana at `http://localhost:3000`. The Compose file binds all three ports to localhost. Stop the stack with:

```powershell
docker compose --env-file .env.observability -f compose.observability.yaml down
```

`down -v` also deletes the local Prometheus and Grafana history. Prometheus alerts are visible in its UI, but no Alertmanager receiver is configured, so they do not send Slack or other notifications. These metrics are operational observability; they do not compare incoming data with a training baseline or detect statistical/data drift. The probability histogram is aggregate but can still reveal population-level behavior, so use access controls and retention limits before exposing monitoring outside a development machine. Thresholds in the included alerts are starter examples and need service-specific SLOs before production use. For AWS, keep metrics traffic private and inject the same token through a secrets manager; this local Compose setup does not deploy or secure AWS monitoring resources.

## CI and continuous deployment

The CI workflow runs on pull requests and pushes to `main`. It checks style and syntax, runs the tests, creates a synthetic dataset, runs a training smoke check, then builds and starts a container to check the health endpoints. This smoke image is not published and its synthetic model is never deployed.

The CD workflow runs after a successful CI run on `main`. It uses GitHub OIDC to access AWS, downloads a **versioned, approved** model artifact pair from S3, checks it against the configured artifact digest, builds and smoke-checks the image, pushes a unique commit-and-run-tagged image to ECR, and updates an ECS Fargate service. Deployment waits for ECS stability and can optionally check the public `/ready` endpoint. The workflow is disabled until the repository variable `AWS_DEPLOY_ENABLED` is set to `true`.

### AWS/GitHub setup required before enabling CD

Create the AWS resources first: the ECR repository with image tag immutability enabled, approved model artifact in S3, ECS cluster and service, task execution role, CloudWatch log group, VPC/security groups, and load balancer. Configure ECS deployment circuit-breaker rollback on the service. The task definition template assumes Fargate, 0.5 vCPU, 1 GB memory, container port 8080, and log group `/ecs/telecom-churn-api` by default.

Create a GitHub Environment named `production`, and add these environment variables:

| Variable | Purpose |
| --- | --- |
| `AWS_REGION` | AWS deployment region; defaults to `ap-southeast-2` |
| `ECR_REPOSITORY` | Existing ECR repository name; defaults to `telecom-churn-api` |
| `ECS_CLUSTER_NAME` | Existing ECS cluster name |
| `ECS_SERVICE_NAME` | Existing ECS service name |
| `ECS_TASK_EXECUTION_ROLE_ARN` | Task execution role used by Fargate to pull from ECR and write CloudWatch logs |
| `MODEL_ARTIFACT_S3_PREFIX` | Immutable S3 prefix containing `churn_model.skops` and `churn_model.json` |
| `MODEL_ARTIFACT_SHA256` | Approved artifact digest recorded in the JSON metadata |
| `ECS_LOG_GROUP_NAME` | Existing CloudWatch log group; defaults to `/ecs/telecom-churn-api` |
| `SERVICE_HEALTHCHECK_URL` | Optional HTTPS load-balancer base URL; CD checks its `/ready` route |

Add the environment secret `AWS_DEPLOY_ROLE_ARN` for an IAM role that trusts this GitHub repository's `production` environment through OIDC. Grant it only the required ECR push, S3 read, ECS deploy, and `iam:PassRole` access to the task execution role. The AWS role is restricted to account `423716910083` by the workflow. Separately, add the repository variable `AWS_DEPLOY_ENABLED=true` only after the AWS resources and GitHub environment values are ready. No AWS access keys are used by the workflow.

The GitHub OIDC role trust policy must restrict the audience to `sts.amazonaws.com` and the subject (`token.actions.githubusercontent.com:sub`) to this repository's `production` environment. Use the exact subject format GitHub currently issues for this repository: repositories created on or after 15 July 2026 use immutable owner and repository IDs in the subject, so the older name-only subject string may fail. Check GitHub's [OIDC subject claim documentation](https://docs.github.com/en/actions/reference/security/oidc) and the AWS credentials action's [trust policy guidance](https://github.com/aws-actions/configure-aws-credentials#configuring-iam-to-trust-github) when creating the role. If environment protection is enabled, deployments wait for its approval. Keep the S3 model prefix immutable/versioned; changing the model means updating both the prefix and matching digest.

## Current scope and production gaps

Implemented in the repository:

- Explicitly selected YAML profiles with validation
- Training-data checks, typed API input validation, and ID removal
- Six-model-variant cross-validation comparison, including a service-count feature experiment and one-standard-error parsimony rule
- Training-only sigmoid calibration and F2 threshold selection, followed by holdout evaluation and quality gates
- Local MLflow experiment tracking and safe `skops` model artifacts with metadata and integrity digests
- DVC tracking for the local training CSV, reproducible model training, and comparable metrics
- FastAPI prediction, liveness, and readiness routes
- Prometheus API metrics, starter alert rules, and a provisioned local Grafana dashboard
- Non-root Docker image, CI checks, and a gated ECR/ECS CD workflow template

Still needed before a real production service:

- Provisioned AWS resources, an OIDC deployment role, and active deployment variables/secrets
- A shared DVC S3 remote so other workspaces can pull the tracked dataset and model cache
- A real-data training/release pipeline that publishes an approved immutable model artifact to S3
- Shared, durable MLflow tracking/artifact storage and governed model registry/approval
- Governed model approval and automated promotion between environments
- Business-approved model-quality thresholds and a business-selected classification threshold
- Subgroup performance review and confidence intervals for evaluation metrics
- Production deployment and secrets management for the monitoring stack, data-quality/drift monitoring against a versioned baseline, and alert delivery (for example, Slack)
- An explicit API access-control design, rate limits, and deployment security controls
- Rollback, incident runbooks, and scheduled/event-driven retraining
- Load, security, and broader end-to-end integration tests beyond the current CI smoke checks

These are next steps for a production service; the right choices depend on its availability, latency, privacy, and business requirements.

## Configuration

Configuration selection is explicit: pass a path to `load_config()` or set `TELECOM_CHURN_CONFIG` to a YAML profile. `configs/dev.yaml` is for local training and API development; `configs/prod.yaml` is the container/inference profile. Paths are resolved relative to the repository root. Review the quality-gate thresholds against a frozen, representative evaluation set and business costs before production promotion. Do not put credentials or secrets in YAML files.

## License

Licensed under the Apache License 2.0. See [LICENSE](LICENSE).
