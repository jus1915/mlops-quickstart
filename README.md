# Demo MLOps Stack

이 프로젝트는 **MLflow**, **Airflow**, **Docker**를 묶어서 간단한 MLOps 파이프라인을 구현한 예제입니다.  
Autoencoder(사실상 PCA 기반)의 재구성 오차를 추적하면서 주기적으로 재학습하고, 모델 레지스트리에 베스트 버전을 자동 승격한 뒤 FastAPI 서버로 서빙합니다.

## 구성 요소
- `mlflow_pyfunc_ae.py` – PCA Autoencoder 학습, MLflow 로깅, 모델 레지스트리 등록
- `promote_if_ok.py` – 새로운 런이 기존 Production 모델보다 좋으면 자동으로 Stage 승격
- `retrain_every_6h.py` – Airflow DAG (6시간 주기)로 학습→등록→승격을 오케스트레이션
- `server.py` – FastAPI 기반 추론 서버 (MLflow Model Registry에서 최신 Production 모델을 로드)
- `docker-compose.yml` / `Dockerfile` – MLflow 서버, Airflow, 추론 API를 컨테이너로 실행

## 디렉터리 구조
```
mlops-quickstart/
├── docker-compose.yml
├── Dockerfile
├── mlflow_pyfunc_ae.py
├── promote_if_ok.py
├── retrain_every_6h.py
├── server.py
├── requirements.txt
├── dags/                # Airflow DAG 폴더 (필요 시 추가)
├── .mlflow/             # MLflow 서버용 백엔드/DB 볼륨
└── mlruns/              # MLflow artifact 저장소
```

## 빠른 시작 (Docker)
1. **선행 조건**: Docker + Docker Compose, 6GB 이상 메모리.
2. (리눅스/맥) `export AIRFLOW_UID=$(id -u)` / (파워셸) `setx AIRFLOW_UID 50000`
3. 프로젝트 루트(`mlops-quickstart/`)에서 `docker compose up --build`
4. 서비스 URL  
   - MLflow Tracking: http://localhost:5000  
   - Airflow Webserver: http://localhost:8080 (standalone 모드, 로그에 기본 계정 표시)  
   - FastAPI Server: http://localhost:8000/docs
5. Airflow UI에서 `ae_retrain_every_6h` DAG를 활성화하면 주기적으로 학습이 실행됩니다.

> Airflow 컨테이너는 부팅 시 `requirements.txt`를 설치하므로, DAG 안에서 Python 모듈을 그대로 재사용할 수 있습니다.

## 로컬에서 학습만 실행하고 싶다면
```bash
pip install -r requirements.txt
export MLFLOW_TRACKING_URI=http://localhost:5000  # 혹은 원하는 URI
python mlflow_pyfunc_ae.py
```
출력된 `run_id`, `model_version`을 `promote_if_ok.py`에 전달하면 수동으로 승격 여부를 확인할 수 있습니다:
```bash
python promote_if_ok.py \
  --model-name demo_autoencoder \
  --model-version 3 \
  --run-id <RUN_ID> \
  --metric-name val_rmse
```

## 추론 서버
FastAPI 서버는 `models:/demo_autoencoder/Production` URI를 기본으로 사용합니다. 다른 모델을 사용하려면 `MODEL_URI` 환경 변수를 주입하세요.
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"records": [{"mean radius": 17.99, "mean texture": 10.38, ...}]}'
```

## 커스터마이징 포인트
- `TrainingConfig`로 잠재 차원, 테스트 비율, Tracking URI 등을 쉽게 바꿀 수 있습니다.
- Airflow DAG `params` 값을 조정하면 배포 주기, 모델 이름 등을 UI에서 바로 변경할 수 있습니다.
- Docker Compose에 MinIO/S3 같은 외부 artifact 저장소를 붙여 실전형 스택으로 확장할 수 있습니다.
