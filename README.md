# Cloud Service Incident Prediction using LSTM (RNN)
# By: NIKIHL J | A869145025037 , ADITYA D NAIK | A869145025027


## Project Overview
This project predicts whether a cloud service is likely to experience an incident (failure) using historical infrastructure events and system logs.

The project simulates a cloud monitoring environment and builds an end-to-end machine learning workflow including:

* Synthetic cloud dataset generation
* Data preprocessing and feature engineering
* Sequence preparation for LSTM
* Incident prediction using RNN (LSTM)


The objective is to identify potential service failures before they occur and support proactive cloud monitoring.

---

## Problem Statement

Cloud systems generate large amounts of operational data such as:

* CPU utilization
* Memory consumption
* Network latency
* Error responses
* Request volume
* Service logs

Analyzing these signals manually becomes difficult at scale.

This project uses an LSTM model to learn patterns from previous events and predict:

* `0 → Stable System`
* `1 → Incident Likely`

---

## Tech Stack

### Programming

* Python

### Libraries

* NumPy
* Pandas
* TensorFlow / Keras
* Scikit-learn



### Model

* LSTM (Long Short-Term Memory)

---

## Project Structure

```plaintext
cloud-service-incident-prediction/

data/
├── raw/
│     └── cloud_logs_raw.csv
│
└── processed/
      └── cloud_logs_processed.csv

src/
├── 01_generate_dataset.py
├── 02_preprocess.py
├── 03_train_model.py
└── 04_predict.py

models/
└── incident_lstm.keras

outputs/



requirements.txt
README.md
```

---

## Dataset Features

| Feature         | Description                 |
| --------------- | --------------------------- |
| timestamp       | Event timestamp             |
| cpu_usage       | CPU utilization             |
| memory_usage    | Memory utilization          |
| network_latency | Network response time       |
| error_code      | Service error category      |
| request_count   | Number of incoming requests |
| status_log      | System event description    |
| incident        | Target variable             |

---

## Workflow

### 1. Dataset Generation

Synthetic cloud monitoring records are generated.

Includes:

* Missing values
* Duplicate rows
* Error logs
* Incident patterns

Output:

```plaintext
cloud_logs_raw.csv
```

---

### 2. Data Preprocessing

Operations performed:

* Duplicate removal
* Missing value handling
* Label Encoding
* Feature Scaling
* Timestamp feature extraction

Output:

```plaintext
cloud_logs_processed.csv
```

---

### 3. Model Training

Model Architecture:

```plaintext
Input
↓
LSTM
↓
Dropout
↓
Dense
↓
Sigmoid Output
```

Training Parameters:

* Epochs: 15–30
* Batch Size: 32–64
* Optimizer: Adam
* Loss: Binary Crossentropy

Output:

```plaintext
incident_lstm.keras
```

---

### 4. Prediction

Sample Output:

```plaintext
Prediction Score: 0.572

Incident Likely
```

---

## Results

Model successfully performs:

* Cloud event analysis
* Sequence learning using LSTM
* Incident prediction
* Dashboard visualization

Sample Model Result:

```plaintext
Accuracy: 56.66%
Prediction: Incident Likely
```

---

## Installation

Install dependencies:

```bash
pip install -r requirements.txt
```

Run project:

```bash
python src/01_generate_dataset.py
python src/02_preprocess.py
python src/03_train_model.py
python src/04_predict.py
```

---

## Future Improvements

* Use real cloud monitoring datasets
* Add FastAPI deployment
* Docker containerization
* Real-time prediction pipeline
* MLOps automation
* Kubernetes deployment

---

## Author

Nikhil J.

MCA | Data Analytics | DevOps | MLOps | Cloud
