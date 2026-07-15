## Bank Customer Churn - End-to-End ML Project

### Purpose

Build and deploy a machine-learning app that predicts whether a bank customer is likely to churn. The project covers the full workflow: data validation, feature engineering, model training, API serving, Docker packaging, CI/CD, and AWS deployment.

### Problem solved & benefits

- Predicts customers likely to leave so retention teams can act earlier.
- Makes the model usable through a REST API and a browser UI, not only notebooks.
- Uses Docker and GitHub Actions for repeatable builds.
- Tracks experiments and model artifacts with MLflow.
- Deploys the app on AWS ECS Fargate behind an Application Load Balancer.

### What I built

- Data pipeline with loading, cleaning, Great Expectations validation, preprocessing, and feature engineering.
- XGBoost churn classifier with class imbalance handling.
- MLflow tracking for metrics, parameters, feature metadata, and model artifacts.
- FastAPI inference service with `/predict` and `/` health check endpoints.
- Gradio UI mounted at `/ui` for manual prediction testing.
- Docker image published to Docker Hub as `zhannur06/bank_churn_app:latest`.
- AWS deployment using ECS Fargate, VPC networking, security groups, CloudWatch logs, target group health checks, and an Application Load Balancer.

### Deployment flow

- Push to `main` triggers GitHub Actions.
- GitHub Actions builds and pushes the Docker image to Docker Hub.
- ECS task definition pulls `zhannur06/bank_churn_app:latest`.
- ECS service runs the container on Fargate.
- ALB listens on HTTP `80` and forwards traffic to container port `8000`.
- Health checks call `/`; users open `/ui` or call `/predict`.

### Model performance

The model prioritizes recall because missing a real churner is costly.

```text
Precision: 0.487
Recall:    0.811
F1 Score:  0.609
ROC AUC:   0.869
```

### Roadblocks & fixes

- ECS cluster creation failed because of a service-linked role issue. Verified `AWSServiceRoleForECS` and recreated the cluster with a new name.
- A failed CloudFormation stack blocked the original cluster name. Used `bank-churn-cluster_1`.
- Task definition failed because container memory exceeded task memory. Aligned container limits with task CPU/memory.
- ALB DNS timed out at first. Verified listener `HTTP:80`, target group port `8000`, security group rules, and healthy target status.
- HTTPS failed because only HTTP was configured. Production would need ACM certificate and HTTPS listener.
- Docker serving needed a stable model path. Bundled the model under `src/serving/model` and copied it to `/app/model`.

### Run locally

```powershell
python scripts\run_pipeline.py --input data\raw\Customer-Churn-Records.csv --target Exited
uvicorn src.app.main:app --host 0.0.0.0 --port 8000
```

Open:

```text
http://localhost:8000/
http://localhost:8000/docs
http://localhost:8000/ui/
```

### Docker

```powershell
docker build -t bank-churn-app -f dockerfile .
docker run --rm -p 8000:8000 bank-churn-app
```

Or run the published image:

```powershell
docker pull zhannur06/bank_churn_app:latest
docker run --rm -p 8000:8000 zhannur06/bank_churn_app:latest
```

### API example

```powershell
curl -X POST http://localhost:8000/predict `
  -H "Content-Type: application/json" `
  -d "{\"CreditScore\":619,\"Geography\":\"France\",\"Gender\":\"Female\",\"Age\":42,\"Tenure\":2,\"Balance\":0,\"NumOfProducts\":1,\"HasCrCard\":1,\"IsActiveMember\":1,\"EstimatedSalary\":101348.88,\"Complain\":1,\"Satisfaction Score\":2,\"Card Type\":\"DIAMOND\",\"Point Earned\":464}"
```

Example response:

```json
{"prediction": "Likely to exit"}
```
