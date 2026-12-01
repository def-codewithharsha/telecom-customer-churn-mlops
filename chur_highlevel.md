# Telecom Churn MLOps: Beginner Project Walkthrough

This guide explains the project in plain language, from its purpose and folders to how training, model files, the API, Docker, and GitHub Actions work together. It follows the current repository code.

> **Project status:** The code trains and serves a churn model locally, uses DVC for local data/model pipeline versioning, and has CI plus an AWS deployment workflow template. A local Prometheus/Grafana stack monitors API traffic and aggregate predictions. A shared DVC S3 remote and AWS infrastructure are not configured. Slack notifications and automated data-drift monitoring are not implemented.

## 1. What the project does

The project predicts whether a telecom customer is likely to leave the service. It accepts a set of customer details and returns:

- a churn label (`Yes` or `No`);
- the estimated churn probability;
- the threshold used to turn that probability into a label;
- the selected model name and version.

The prediction is a risk estimate, not a guarantee. A business would use it to prioritize retention outreach, then measure whether the outreach actually prevents churn.

The main flow is:

```mermaid
flowchart LR
    A[CSV training data] --> B[Load configuration]
    B --> C[Validate rows and columns]
    C --> D[Prepare features]
    D --> E[Compare 5 algorithms x 2 feature sets]
    E --> F[Calibrate and choose threshold]
    F --> G[Evaluate holdout and release gates]
    G --> H[Log run to MLflow]
    G --> I[Save model and metadata]
    I --> J[FastAPI prediction service]
    J --> K[Docker container]
    K --> L[GitHub Actions CI]
    L --> M[Optional gated AWS deployment workflow]
```

## 2. Important words in everyday language

| Term | Plain meaning in this project |
| --- | --- |
| Feature | An input column, such as `tenure` or `Contract`. |
| Target/label | The answer the model learns to predict; here it is `Churn`. |
| Training | Fitting a model to examples with known answers. |
| Holdout | A reserved part of the data used to estimate performance after fitting. |
| Cross-validation (CV) | Repeating fit-and-score across several training folds to compare candidates more reliably. |
| Average precision / PR-AUC | A score for how well the model ranks likely churners ahead of non-churners, useful when churn is the minority class. |
| Calibration | Adjusting model probabilities so values such as 0.7 are closer to a 70% observed event rate. |
| Threshold | The probability cutoff that changes a probability into `Yes` or `No`. |
| Artifact | A saved output of training. Here it is the fitted model plus a JSON metadata file. |
| CI | Automated checks that run when code changes. |
| CD | The controlled process that packages and deploys a release. |

## 3. Repository structure

```text
telecom-customer-churn-mlops/
├── .github/workflows/
│   ├── ci.yml
│   └── deploy.yml
├── configs/
│   ├── dev.yaml
│   └── prod.yaml
├── data/
│   ├── raw/                 CSV ignored by Git; DVC pointer is committed
│   ├── interim/             Reserved for intermediate data
│   └── processed/           Reserved for prepared data
├── ecs/
│   └── task-definition.json ECS Fargate task template
├── models/                  Generated model files stored in DVC cache
├── dvc.yaml                 DVC training and metrics pipeline
├── dvc.lock                 DVC record of input/output hashes after dvc repro
├── .dvc/                    DVC project config; local cache is ignored
├── reports/churn_metrics.json DVC-comparable aggregate model metrics
├── observability/
│   ├── prometheus/          Scrape configuration and starter alert rules
│   └── grafana/             Provisioned datasource and dashboard
├── scripts/
│   ├── create_ci_dataset.py Synthetic data for CI only
│   ├── run_dvc_training.py  DVC entry point selecting the dev config
│   └── export_dvc_metrics.py Compact DVC metrics summary
├── src/telecom_churn/
│   ├── api.py
│   ├── config.py
│   ├── data.py
│   ├── estimators.py
│   ├── exception.py
│   ├── features.py
│   ├── logger.py
│   ├── mlflow_tracking.py
│   ├── model_artifact.py
│   ├── model_evaluation.py
│   ├── model_trainer.py
│   ├── metrics.py            Prometheus metric definitions and updates
│   ├── predict.py
│   ├── schema.py
│   └── train.py
├── tests/
├── Dockerfile
├── .dockerignore
├── .gitignore
├── README.md
├── LICENSE
├── pyproject.toml
├── requirements.txt
├── requirements-training.txt
└── requirements-dev.txt
```

There is no separate `pipelines/` folder in the current code. `train.py` starts training, `model_trainer.py` coordinates the training steps, and `predict.py` contains the reusable inference service.

### Root-level helper files

- `README.md` is the short project homepage: setup, data, training, API, Docker, CI/CD, and AWS notes.
- `LICENSE` says the project is distributed under Apache License 2.0.
- `.gitignore` keeps local datasets, generated models, logs, virtual environments, caches, and local MLflow files out of Git. This prevents accidental commits of large or sensitive data and machine-specific outputs.
- `.dockerignore` keeps items such as Git history, local environments, data, notebooks, tests, and editor files out of the Docker build context. The trained model files are intentionally available to the Docker build because the image needs its model.
- `.gitkeep` files are empty placeholders that let Git retain otherwise empty data/model folders.

## 4. Python packaging and dependency files

### `pyproject.toml`

This is the package/build configuration:

- `[build-system]` selects setuptools and wheel to build/install this project.
- `[project]` gives the package its name, version, description, and supported Python range (`>=3.11,<3.13`).
- `dynamic = ["dependencies"]` means the base dependency list comes from `requirements.txt` instead of being repeated here.
- `[tool.setuptools.packages.find]` tells setuptools to find Python packages under `src/`.
- `[tool.ruff]` sets Ruff's line length and Python target. Ruff checks style and common mistakes.
- `[project.optional-dependencies].dev` lists tools for development, including pytest, Ruff, MLflow, and HTTP test support.

The editable install command (`python -m pip install -e ".[dev]"`) installs the package while allowing code edits to take effect without reinstalling it.

### Requirements files

- `requirements.txt`: application/runtime packages plus CatBoost and XGBoost. The serving container needs the model library used by the model selected during training.
- `requirements-training.txt`: includes runtime requirements and adds the pinned MLflow dependency.
- `requirements-dev.txt`: includes training requirements and development tools such as pytest and Ruff.
- The `dev` optional dependency group also installs pinned DVC with its S3 backend. DVC is kept out of the serving image and CI's test-only dependency list.

Pinning versions makes developer, CI, and container environments more reproducible. Updating a pin should be deliberate because models can depend on library serialization formats.

## 5. DVC data and pipeline versioning

`dvc add data/raw/churn.csv` stores the data content in `.dvc/cache` and creates `data/raw/churn.csv.dvc`, a small pointer file that belongs in Git. Git does not receive the CSV itself. The first pointer is already present in this workspace. Updating the dataset means running `dvc add` again and committing the new pointer.

`dvc.yaml` defines a `train` stage and a `report` stage. The training stage depends on the CSV pointer's content, development config, requirements, and source code. It stores the model file and JSON metadata in DVC cache. The report stage extracts selected numeric scores into `reports/churn_metrics.json`, a small metrics file that Git stores and `dvc metrics show` can display. `dvc.lock` records the hashes of the inputs and outputs for a run.

Useful commands are `dvc repro` to run only stages affected by changes, `dvc status` to inspect changes, `dvc metrics show` to display saved scores, and `dvc dag` to draw the stage order. DVC's cache is local right now. A fresh clone cannot download the CSV or model outputs until a shared remote is configured. S3 remote setup requires a real bucket and AWS credentials; use [DVC's S3 remote guide](https://dvc.org/doc/user-guide/data-management/remote-storage/amazon-s3), and keep credentials out of Git.

## 6. Configuration: `configs/` and `config.py`

### `configs/dev.yaml` and `configs/prod.yaml`

These YAML files hold settings that may differ between local development and model serving, so those values do not need to be scattered through Python code. Both currently describe project metadata, data settings, training/calibration settings, release quality gates, and logging level.

`dev.yaml` points at the local raw CSV. `prod.yaml` is the container/inference profile; the API does not load training data at startup, but the shared configuration schema still requires a data path entry.

Select a profile explicitly in PowerShell:

```powershell
$env:TELECOM_CHURN_CONFIG = "configs/dev.yaml"
```

The code intentionally does not silently assume `dev.yaml`. An explicit profile helps prevent a deployed process from accidentally starting with development settings.

### `src/telecom_churn/config.py`

This module converts untrusted YAML into validated Python configuration objects.

**Imports:**

- `os` reads `TELECOM_CHURN_CONFIG`.
- `Path` handles file paths consistently on Windows/Linux.
- `yaml.safe_load` reads YAML without constructing arbitrary Python objects.
- `dataclass` creates simple typed containers for settings.
- `Mapping`, `Any`, and `math` help validate values and numeric ranges.
- `ConfigurationError` gives callers a project-specific error when settings are missing or invalid.

**Configuration classes:**

- `DataConfig`: dataset path and target column name.
- `TrainingConfig`: holdout fraction, F-beta weight, calibration method, and model output path.
- `QualityGateConfig`: required CV score, holdout score, and improvement over a simple baseline.
- `AppConfig`: the combined configuration returned to the rest of the program.

**Functions:**

- `find_project_root()` walks upward from the module until it finds `pyproject.toml`; this makes relative paths work from different launch directories.
- `load_config()` selects the supplied path or environment variable, reads YAML, rejects unknown keys, validates value types/ranges, resolves project-relative paths, and returns an `AppConfig`.
- `_require_mapping()` checks that a required YAML section is a mapping/object.
- `_check_keys()` rejects misspelled or unsupported settings instead of silently ignoring them.
- `_require_nonempty_string()` checks required string values.
- `_require_integer()` validates integer settings and prevents booleans from being treated as integers.
- `_require_metric()` checks a quality-gate value is a finite number from 0 to 1.
- `_resolve_path()` turns a relative path into a project-root-based path while preserving absolute paths.

## 7. Logging and error handling

### `src/telecom_churn/logger.py`

The logger module creates consistent application logs. Logs go to standard output so they appear in the terminal, Docker logs, and container log collection.

**Imports:**

- `json` turns a log event into one structured JSON object.
- `logging` provides Python's logging framework.
- `os` reads optional environment settings such as `LOG_LEVEL`, `LOG_FORMAT`, and `SERVICE_NAME`.
- `sys.stdout` is the output stream.
- `time.gmtime` and `datetime` format timestamps in UTC.
- `Any` is used for the JSON payload's flexible values.

**Constant:** `_DEFAULT_SERVICE_NAME` supplies `telecom-churn` when `SERVICE_NAME` is not set.

**Class `_JsonFormatter`:** extends Python's `logging.Formatter`. Its `format(record)` method builds fields for timestamp, level, logger name, message, service, and process ID. It optionally adds request/trace IDs and exception/stack text when those values exist, then returns one JSON line.

**Functions:**

- `configure_logging(level=None)` chooses `LOG_LEVEL` or the passed level (default `INFO`), checks it, selects JSON or human-readable text output using `LOG_FORMAT`, and configures the root logger once. `force=True` replaces earlier handlers so messages are not duplicated.
- `get_logger(name)` returns a named logger, usually with `__name__`, so each module's messages identify their source. It does not configure handlers itself; startup calls `configure_logging()`.

Training configures logging after loading its config. The API configures logging during FastAPI startup.

### `src/telecom_churn/exception.py`

This file defines names for expected project failures. The classes have no custom methods; their value is that other modules can raise and catch specific failure categories.

- `TelecomChurnError`: common base for project errors.
- `ConfigurationError`: configuration is missing, malformed, or invalid.
- `DataValidationError`: training data violates its contract.
- `PredictionInputError`: prediction features do not match what the model expects.
- `ModelQualityGateError`: training evaluation did not meet release requirements.

These errors are defined here so modules can communicate problems clearly without importing each other in a circle.

## 8. Starting the training workflow

### `src/telecom_churn/train.py`

This is the command-line entry point. When you run `python -m telecom_churn.train`, Python calls `main()`.

**Imports:** it gets configuration from `config.py`, data from `data.py`, logging functions from `logger.py`, and the training orchestration function from `model_trainer.py`.

**`main()` steps:** load the explicitly selected profile, configure logs, load and validate the CSV, call `train_model()`, then log the selected model and holdout metrics. The `if __name__ == "__main__"` block makes this module executable while still allowing it to be imported.

### `src/telecom_churn/data.py`

This module reads the configured CSV and checks its basic structure before training.

**Imports:** `Path` and pandas handle paths and CSV data; `AppConfig` supplies settings; `DataValidationError` reports data problems; `get_logger` records successful loading; `CustomerFeatures` provides the expected input column contract.

**Functions:**

- `load_raw_data(config)` checks that the file exists, reads it with `pandas.read_csv`, wraps common file/parser/encoding problems in `DataValidationError`, calls the validator, logs row/column counts, and returns a DataFrame.
- `validate_raw_data(dataframe, target_column)` rejects empty data, duplicate column names, a missing target, missing labels, or feature columns that do not match `CustomerFeatures`. Recognized ID columns (`customerID`, `customer_id`, or `id`) are allowed in the CSV because they are removed later.

This is structural validation, not full statistical data-quality monitoring. The feature module also checks values and types.

## 9. Input schema and feature preparation

### `src/telecom_churn/schema.py`

This module defines the serving contract with Pydantic.

**Imports:** `Literal` limits a field to known text values; Pydantic's `BaseModel`, `ConfigDict`, and `Field` build and validate the request model.

The aliases (`YesNo`, `Contract`, `PaymentMethod`, and others) define allowed categories. `CustomerFeatures` lists all 19 inputs, sets numeric ranges, permits `TotalCharges` to be null, and uses `extra="forbid"` so unexpected columns are rejected. The same feature names are used to validate training data, helping keep training and prediction aligned.

### `src/telecom_churn/features.py`

This module separates the target, validates feature values, creates optional engineered features, and builds preprocessing for models.

**Imports:** pandas handles tabular data; Pydantic `TypeAdapter`/`ValidationError` validate values against the API schema; scikit-learn `ColumnTransformer`, `SimpleImputer`, `Pipeline`, `OneHotEncoder`, and `StandardScaler` build transformations; project config, errors, and schema provide settings and contracts.

**Constant:** `CATEGORICAL_FEATURES` lists the string-valued customer columns CatBoost receives as native categorical features.

**Functions:**

- `split_features_target(dataframe, config)` removes the target column from inputs, converts numeric-looking columns to numeric values, removes recognized ID columns, checks that the feature names match the API schema, validates values, converts `Churn` labels from `Yes`/`No` to `1`/`0`, and returns `(features, target)`.
- `add_service_count_features(features)` derives support, streaming, and total active-service counts. It preserves missing values in derived counts when the source values were incomplete so the numeric model pipeline can impute them.
- `prepare_catboost_features(features)` copies the input DataFrame, ensures categorical columns are strings, and replaces missing category values with a stable placeholder. It keeps the columns as a DataFrame because CatBoost uses their names.
- `build_preprocessor()` creates a `ColumnTransformer`: numeric columns get median imputation and scaling; categorical columns get most-frequent imputation and one-hot encoding. Unknown categories at inference are ignored rather than crashing.
- `_validate_feature_values(features)` checks non-missing values against the matching Pydantic field rules and collects a small number of clear error examples.

Preprocessing lives inside each candidate's scikit-learn `Pipeline`. During CV, each fold learns its own imputers/encoders from that fold's training data. That reduces information leakage and makes the same transformations run when serving predictions.

## 10. Candidate models and model training

### `src/telecom_churn/estimators.py`

This module contains `CatBoostClassifierAdapter`, a small scikit-learn-compatible wrapper around CatBoost.

**Imports:** CatBoost does the actual model fitting; `BaseEstimator` and `ClassifierMixin` provide scikit-learn conventions; pandas handles the named input columns; NumPy stores fitted feature names; `Any` types the target input.

CatBoost's own list-valued `cat_features` constructor argument did not pass scikit-learn's clone check in CV. The adapter keeps these names as an immutable tuple in its own constructor. Its `fit(features, target)` checks the DataFrame and required categorical columns, creates the underlying CatBoost classifier with a list of category names, fits it, and exposes `classes_`, `n_features_in_`, and `feature_names_in_`. `predict()` and `predict_proba()` delegate to the fitted CatBoost model. This lets CV clone the adapter and lets the prediction API use the standard estimator interface.

### `src/telecom_churn/model_trainer.py`

This is the main training coordinator. It creates the algorithms, compares them, calibrates the winner, evaluates it, enforces release gates, logs to MLflow, and saves the artifact.

**Imports:** NumPy/Pandas hold data and calculations; scikit-learn provides estimators, `CalibratedClassifierCV`, the prior baseline, CV, data splitting, pipelines, and function transformers; XGBoost and the CatBoost adapter supply boosted-tree candidates; project modules provide config, features, logging, MLflow, artifact saving, and evaluation.

**Constants:** `SELECTION_METRIC` is `average_precision`; `CV_FOLDS` is 5.

**Functions:**

- `_build_candidates(config)` builds five algorithms: logistic regression, random forest, extra trees, XGBoost, and CatBoost. Each has a normal feature variant and one with service-count features, for ten candidates total. The first four use the shared one-hot preprocessing. CatBoost uses its native categorical input preparation. Hyperparameters are starting candidate settings, not an exhaustive search.
- `train_model(dataframe, config)` splits features/target, creates a stratified training/holdout split and CV folds, compares candidates, computes a simple prior baseline, selects a model, calibrates it, obtains out-of-fold training probabilities, chooses an F-beta threshold, fits/evaluates on the reserved holdout, checks release gates, logs results, and saves only if gates pass.
- `_compare_candidates(...)` cross-validates every candidate on the same training folds and records mean, standard deviation, and standard error for ROC-AUC, average precision, precision, recall, and F1.
- `_select_candidate(candidate_results)` picks the candidate with the highest mean average precision. If its engineered service-count variant beats its matching raw-feature model by less than one standard error, it chooses the simpler raw-feature version.
- `_evaluate_prior_baseline(...)` measures an always-predict-the-class-prior dummy classifier on the same CV folds. It gives a minimum reference point.
- `_save_model_bundle(...)` records model name/version, target, threshold, calibration method, MLflow run ID, and evaluation results, then saves the fitted estimator via the safe artifact module.

Class imbalance is handled with class weights for the linear and forest candidates, CatBoost's balanced class weighting, and an average-precision selection metric. Candidate scores are compared using the same folds; the final holdout is used for the release checks, not candidate tuning within a single training run.

### `src/telecom_churn/model_evaluation.py`

This module contains the metric calculations and release-gate logic.

**Imports:** NumPy/Pandas handle arrays and labels; scikit-learn metric functions calculate ranking, probability, and classification results; `BaseEstimator` describes the model; `AppConfig` supplies release-gate settings.

**Functions:**

- `select_fbeta_threshold(target, probabilities, beta)` validates input probabilities and searches the precision-recall curve for the threshold that maximizes F-beta. Here beta is 2 by default, which weights recall more than precision. This is a project policy assumption, not a business-approved threshold.
- `_calibration_table(target, probabilities)` groups predictions into quantile bins and compares average predicted probability with the observed churn rate in each bin.
- `evaluate_holdout(model, features, target, threshold, beta)` gets probabilities, applies the supplied threshold, and returns average precision, ROC-AUC, Brier score, log loss, precision, recall, F1, F-beta, confusion matrix, classification report, and reliability table.
- `evaluate_release_gate(...)` checks minimum CV average precision, minimum holdout average precision, and improvement over the prior baseline. It returns passed/failed checks and explanations.

Average precision and ROC-AUC assess ranking across thresholds. Precision, recall, F1/F-beta, and the confusion matrix depend on the chosen threshold. Brier score and log loss assess probability quality.

## 11. MLflow tracking and saved model files

### `src/telecom_churn/mlflow_tracking.py`

This module records training evidence in MLflow.

**Imports:** `os` reads `MLFLOW_TRACKING_URI`; MLflow and its data/sklearn modules create experiments, runs, and model artifacts; Pandas describes the dataset; `infer_signature` documents input/output shape; scikit-learn types annotate model objects; project config and the safe-type list are reused.

**`log_mlflow_run(...)`:** selects the local SQLite URI by default or the URI from the environment, creates/uses the project experiment, records dataset metadata, starts a parent run, logs configuration and policy parameters, and creates a nested child run for each candidate's classifier parameters and CV metrics. It logs holdout, threshold, baseline, and quality-gate metrics plus JSON reports. If the gate passes, it logs the selected fitted model and signature without attaching real customer examples. It returns the parent run ID.

Local MLflow storage is useful on one computer. It is not automatically a shared, backed-up, access-controlled production tracking service.

### `src/telecom_churn/model_artifact.py`

This module writes and loads the model file while checking metadata and integrity.

**Imports:** `hashlib` computes SHA-256, `json` reads/writes metadata, `os.replace` performs final file replacement, `Path` handles files, `Any` types the estimator, `skops.io` saves/loads models without ordinary pickle deserialization, and `TelecomChurnError` reports artifact failures.

**Constants:** `ARTIFACT_SCHEMA_VERSION` identifies the metadata format. `TRUSTED_SKOPS_TYPES` is an explicit allowlist of sklearn internals, project feature functions, CatBoost and XGBoost types used in the pipelines. Adding a type to this list is a security decision: only artifacts from a trusted release source should be loaded.

**Functions:**

- `metadata_path_for(model_path)` chooses a `.json` sidecar beside the model.
- `save_model_artifact(model, model_path, metadata)` writes temporary files, saves via skops, rejects serialized types outside the allowlist, computes model and bundle hashes, validates metadata, then atomically replaces the final files.
- `load_model_artifact(model_path)` requires both files, validates metadata, checks model and bundle digests, optionally checks `MODEL_ARTIFACT_SHA256`, rejects unapproved serialized types, then loads and returns `(model, metadata)`.
- `_sha256_file(path)` hashes a file in chunks so it need not load the entire model into memory.
- `_sha256_artifact(model_path, metadata)` hashes model bytes plus canonical JSON metadata (excluding the bundle hash itself).
- `_validate_metadata(...)` checks schema version, model identity, target, threshold, and digest formats.

The digest detects unexpected changes. In deployment, the expected digest must come from a separately trusted release setting; a hash alone does not prove who created the artifact.

## 12. Prediction service and HTTP API

### `src/telecom_churn/predict.py`

`ModelService` is the non-HTTP prediction layer.

**Imports:** `Path`, `Iterable`, and `Any` describe paths/inputs; `isfinite` checks probabilities and thresholds; Pandas forms a one-row DataFrame; project exceptions distinguish invalid inputs/config/artifacts; `load_model_artifact` verifies and loads the saved model.

**`ModelService.__init__(...)`:** loads the model bundle, uses its threshold unless an override was provided, checks threshold bounds, verifies the model supports `predict_proba`, validates feature names against the API contract when provided, and finds the positive (`1`) class index.

**`ModelService.predict(features)`:** checks missing/extra feature names, builds a one-row DataFrame in the exact expected column order, obtains model probabilities, validates shape and range, compares churn probability with the stored threshold, and returns label, probability, threshold, model name, and version.

### `src/telecom_churn/api.py`

This module connects the prediction service to HTTP using FastAPI.

**Imports:** FastAPI/HTTPException create routes and HTTP errors; Pydantic builds request/response schemas; `asynccontextmanager` defines app startup/shutdown; project modules load settings, logging, the prediction service, and customer schema.

**Classes:**

- `PredictRequest` requires one `features` object and rejects extra top-level fields.
- `PredictResponse` describes the five response values.

**Functions/routes:**

- `lifespan(app)` runs at startup: loads the selected config, configures logging, loads and validates the model bundle, and stores `ModelService` on `app.state`.
- `health()` serves `GET /health`; it says the process is alive.
- `ready()` serves `GET /ready`; it returns 503 until a model service is loaded, then reports ready.
- `predict(request)` serves `POST /predict`; Pydantic validates the request, `ModelService` produces a result, and input mismatch errors become HTTP 422 responses.

FastAPI creates `/docs` automatically; it is an interactive UI for trying the API.

### `src/telecom_churn/metrics.py` and local monitoring files

`metrics.py` defines bounded Prometheus counters, gauges, and histograms for HTTP requests, latency, in-flight requests, loaded model identity, and aggregate prediction outputs. The API's request middleware times requests using route templates (not raw URLs), and successful predictions update the prediction metrics. It intentionally does not attach customer IDs or raw feature values to metrics. The `/metrics` route requires the `PROMETHEUS_METRICS_TOKEN` bearer token.

`compose.observability.yaml` starts the API, Prometheus, and Grafana on localhost. Prometheus scrapes the API every 15 seconds and evaluates starter rules for a scrape outage, high 5xx fraction, and prediction p95 latency. Grafana loads a Prometheus datasource and a dashboard when it starts. `.env.observability.example` is a template for the local Grafana password. `.metrics-token.example` is a template for a shared scrape token mounted as a Docker secret; copy it to `.metrics-token`, replace its contents, and keep the real file out of Git.

These files monitor service behavior and prediction aggregates. They do not compute data drift against a training reference dataset and do not send Slack alerts. For an AWS deployment, the monitoring services, network restrictions, secrets, durable storage, alert receiver, and retention policy still need to be configured.

### `src/telecom_churn/__init__.py`

This file marks `telecom_churn` as a Python package and defines the package version (`0.1.0`).

## 13. Docker image and local running

### `Dockerfile`

The Dockerfile describes how to make a Linux image for the API:

1. Start from Python 3.11 slim.
2. Set Python/runtime and production-config environment defaults.
3. Install the pinned application/model runtime libraries.
4. Copy source code, configs, and the locally generated `.skops` model plus JSON sidecar.
5. Install the package itself.
6. Expose port 8080 and run as non-root UID/GID 10001.
7. Define a health check for `/health` and launch Uvicorn.

The image includes a trained model because the API needs one at startup. The model files are ignored by Git, so training must create them before a local Docker build.

Typical local commands:

```powershell
python -m telecom_churn.train
docker build -t telecom-churn-api:local .
$modelMetadata = Get-Content models/churn_model.json | ConvertFrom-Json
docker run --rm -p 8080:8080 -e "MODEL_ARTIFACT_SHA256=$($modelMetadata.artifact_sha256)" telecom-churn-api:local
```

`/health` checks process liveness; `/ready` checks that the model was loaded. `/docs` can send a test prediction. A local Docker image is a rebuildable file on your computer; it is not source code and should not be committed to Git.

## 14. CI and AWS deployment files

### `.github/workflows/ci.yml`

CI runs on pull requests and pushes to `main`. The workflow:

1. Checks out the repository and sets up Python 3.11.
2. Installs project and development dependencies.
3. Runs Ruff, Python compilation checks, and pytest.
4. Creates a small synthetic CSV using `scripts/create_ci_dataset.py`.
5. Runs training and checks that a non-empty model file and valid digest metadata exist.
6. Builds a Docker image, runs it, verifies the container user, and calls health/readiness endpoints.

The synthetic rows are only a wiring/smoke check; their scores are not meaningful evidence about real customer performance.

### `.github/workflows/deploy.yml`

This is a gated AWS deployment workflow template. It is triggered after CI completes on `main`, but proceeds only if CI succeeded, the commit came from this repository, and `AWS_DEPLOY_ENABLED` is `true`. The workflow:

1. Checks out the exact commit that passed CI.
2. Requires deployment settings and a model artifact digest.
3. Uses GitHub OIDC to assume an AWS IAM role rather than storing long-lived AWS keys.
4. Downloads a versioned model pair from S3.
5. Builds and smoke-checks an image with the expected model digest.
6. Pushes an immutable, run-specific tag to ECR.
7. Renders the ECS task definition and updates the ECS Fargate service.
8. Waits for service stability and optionally checks the deployed `/ready` route.

The workflow does not create AWS resources. Repository/environment values, an OIDC role with least privilege, S3 model artifacts, ECR, ECS, networking, logs, and a reachable service endpoint must exist before deployment can work.

### `ecs/task-definition.json`

This is the ECS Fargate task template. It defines the container, port 8080, production config setting, health check, and CloudWatch Logs driver. The deploy workflow replaces the image and execution role and supplies the model digest/log settings.

### `scripts/create_ci_dataset.py`

This script writes a tiny deterministic synthetic dataset with the required feature columns and target into `data/raw/churn.csv`. CI uses it so the training command can run without access to the real customer CSV. It is not a realistic training/evaluation dataset.

## 15. Tests and how to read them

The `tests/` directory contains pytest checks organized by behavior:

- `test_config.py`: config selection, validation, and paths.
- `test_data_and_features.py`: data loading, schema checks, target splitting, validation, and feature transformations.
- `test_schema.py`: valid and invalid API feature values.
- `test_model_selection.py`: one-standard-error model selection behavior.
- `test_model_quality_gate.py`: release gate pass/fail behavior.
- `test_predict.py`: model loading, metadata/digest checks, feature compatibility, threshold behavior, and predictions.
- `test_api.py`: HTTP routes and startup/readiness behavior.
- `conftest.py`: defines the reusable `churn_dataframe` fixture. A pytest fixture is a small helper that gives tests consistent example data without repeating setup code.

Tests use temporary files or synthetic data so real customer data does not need to be in Git.

## 16. Full training sequence, in simple language

1. You choose a config profile using `TELECOM_CHURN_CONFIG`.
2. `train.py` asks `data.py` to read the CSV.
3. `data.py` checks that the file and required columns are present.
4. `features.py` separates `Churn` from the inputs, drops IDs, validates values, and maps churn labels to 1/0.
5. `model_trainer.py` holds out data, builds five classifier types with two feature variants each, and compares ten candidates with five-fold stratified CV.
6. Average precision is used to select a candidate. A dummy prior model supplies a simple baseline.
7. The selected candidate's probabilities are calibrated. Training-only out-of-fold predictions choose an F2 threshold.
8. The trained model and threshold are evaluated on the holdout. Configured quality gates decide whether an artifact may be saved.
9. `mlflow_tracking.py` records candidates, settings, metrics, and the passing model.
10. `model_artifact.py` saves the model and metadata with digests.
11. The API loads the artifact once at startup. Each `/predict` request is validated, scored, and returned with model metadata.
12. Docker packages the API and model. CI checks the code and container. The separate CD workflow can deploy only after AWS prerequisites are configured.

## 17. What is implemented and what is not

**Implemented in this repository:** local training; five model algorithms and ten candidate variants; data/schema checks; calibration and threshold selection; holdout evaluation and release gates; MLflow local/remote tracking configuration; safe model artifact save/load; FastAPI; non-root Docker image; CI; and a conditional AWS ECR/ECS deployment workflow.

**Still requiring real infrastructure or additional implementation:** provisioned AWS resources and configured secrets/variables; publishing a real approved model artifact to S3; shared durable MLflow storage and model approval; independent fresh evaluation data; a business-approved decision threshold and gate values; API authentication/access controls; production deployment and alert delivery for Prometheus/Grafana; automated drift monitoring; retraining orchestration; and operational runbooks.

The current holdout has been inspected during development. Its metrics are useful for comparing project iterations, but a final performance claim needs a fresh, representative dataset that did not guide model or feature choices.

These gaps do not make the local project useless. They tell a reviewer exactly which parts are working code and which are deployment plans that need an organization's real infrastructure and policies.

## 18. A few commands to remember

```powershell
# Select local configuration
$env:TELECOM_CHURN_CONFIG = "configs/dev.yaml"

# Train and compare candidates
python -m telecom_churn.train

# Start local API
uvicorn telecom_churn.api:app --app-dir src --host 127.0.0.1 --port 8080

# Run code checks/tests when you are ready
ruff check src scripts tests
pytest -q
```

The API starts in a separate terminal. Visit `http://127.0.0.1:8080/docs` to submit a sample customer request.
