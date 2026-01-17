# Automated ML Testing Framework

This project implements an end-to-end A/B testing framework for comparing the performance of multiple machine learning model variants with statistical rigor.

## Features

- **REST API**: FastAPI-based service for serving model predictions
- **Traffic Splitting**: Random 50/50 distribution of requests between model variants
- **Logging**: Persistent storage of prediction requests in SQLite database
- **Analysis Pipeline**: Automated calculation of performance metrics and statistical significance tests
- **Dashboard**: Interactive Streamlit dashboard for visualizing A/B test results
- **Containerization**: Docker and Docker Compose for easy deployment
- **Testing**: Automated unit tests with pytest

## Project Structure

```
.
├── api/
│   └── main.py              # FastAPI application
├── models/
│   ├── train_models.py      # Script to train and save model variants
│   ├── model_A.pkl          # Pre-trained model A
│   └── model_B.pkl          # Pre-trained model B
├── analysis/
│   ├── run_analysis.py      # Analysis and statistical testing script
│   └── dashboard.py         # Streamlit dashboard
├── tests/
│   └── test_api.py          # Unit tests
├── Dockerfile               # Docker image definition
├── docker-compose.yml       # Multi-service orchestration
├── requirements.txt         # Python dependencies
├── submission.yml           # Automation script
└── README.md
```

## Setup and Deployment

### Prerequisites

- Docker and Docker Compose
- Python 3.9+ (for local development)

### Quick Start

1. **Clone and setup**:
   ```bash
   git clone <repository>
   cd automatedMLTesting
   ```

2. **Train models**:
   ```bash
   cd models
   python train_models.py
   cd ..
   ```

3. **Build and run with Docker**:
   ```bash
   docker-compose up --build
   ```

   The API will be available at `http://localhost:8000`

4. **Generate test traffic** (example):
   ```bash
   curl -X POST "http://localhost:8000/predict" -H "Content-Type: application/json" -d '{"features": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]}'
   ```

5. **Run analysis**:
   ```bash
   python analysis/run_analysis.py
   ```

6. **View dashboard**:
   ```bash
   streamlit run analysis/dashboard.py
   ```

   Dashboard available at `http://localhost:8501`

### Manual Setup (without Docker)

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Train models:
   ```bash
   cd models && python train_models.py && cd ..
   ```

3. Start the API:
   ```bash
   uvicorn api.main:app --reload
   ```

4. Run tests:
   ```bash
   pytest tests/
   ```

## API Usage

### Endpoint: `/predict`

**Method**: POST

**Request Body**:
```json
{
  "features": [1.0, 2.0, 3.0, ..., 10.0]
}
```

**Response**:
```json
{
  "request_id": "uuid-string",
  "model_variant": "A",
  "prediction": 0.75,
  "latency_ms": 15.2
}
```

## Analysis and Metrics

The analysis script computes:
- Mean prediction probability for each variant
- Mean latency for each variant
- Statistical significance tests (t-tests) for differences

Results are saved to `analysis/results.json` and displayed in the dashboard.

## Testing

Run automated tests:
```bash
pytest tests/
```

Tests cover:
- API endpoint functionality
- Traffic splitting distribution
- Data logging

## Automation

Use `submission.yml` to automate setup, testing, and deployment. Each step can be executed manually or integrated into CI/CD pipelines.

## Contributing

1. Follow the existing code style
2. Add tests for new features
3. Update documentation
4. Ensure Docker compatibility</content>
<parameter name="filePath">D:\GPP\tasks\automatedMLTesting\README.md