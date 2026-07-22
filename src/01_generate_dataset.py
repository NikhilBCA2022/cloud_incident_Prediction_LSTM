#Imports NumPy.
#Used to generate random values and perform numerical operations.
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

np.random.seed(42)

rows = 20000

# -----------------
# timestamps
# -----------------

start = datetime.now()

timestamps = [
    start + timedelta(minutes=i)
    for i in range(rows)
]

# -----------------
# features
# -----------------

cpu_usage = np.random.randint(20, 100, rows)

memory_usage = np.random.randint(20, 100, rows)

network_latency = np.random.randint(20, 500, rows)

request_count = np.random.randint(
    50,
    3000,
    rows
)

error_code = np.random.choice(
    [
        "NONE",
        "ERR404",
        "ERR500",
        "ERR503"
    ],
    rows
)

status_log = np.random.choice(
    [
        "Healthy",
        "CPU Spike",
        "Memory High",
        "Timeout",
        "Deployment Running",
        "Request Surge",
        "Service Restarted"
    ],
    rows
)

# -----------------
# incident logic
# -----------------

incident = []

for cpu, mem, lat, req, err, log in zip(
    cpu_usage,
    memory_usage,
    network_latency,
    request_count,
    error_code,
    status_log
):

    score = 0

    if cpu > 80:
        score += 1

    if mem > 80:
        score += 1

    if lat > 250:
        score += 1

    if req > 2000:
        score += 1

    if err in [
        "ERR500",
        "ERR503"
    ]:
        score += 2

    if log in [
        "Timeout",
        "CPU Spike",
        "Memory High"
    ]:
        score += 1

    incident.append(
        1 if score >= 3 else 0
    )

# -----------------
# dataframe
# -----------------

df = pd.DataFrame({
    "timestamp": timestamps,
    "cpu_usage": cpu_usage,
    "memory_usage": memory_usage,
    "network_latency": network_latency,
    "error_code": error_code,
    "request_count": request_count,
    "status_log": status_log,
    "incident": incident
})

# -----------------
# missing values
# -----------------

for col in [
    "cpu_usage",
    "memory_usage",
    "network_latency"
]:
    idx = np.random.choice(
        rows,
        100
    )

    df.loc[idx, col] = np.nan

# -----------------
# duplicates
# -----------------

duplicates = df.sample(
    300,
    random_state=42
)

df = pd.concat([
    df,
    duplicates
])

# -----------------
# save
# -----------------

path = (
    "data/raw/"
    "cloud_logs_raw.csv"
)

df.to_csv(
    path,
    index=False
)

print("\nGenerated")

print(df.shape)

print(df.head())

print(
    "\nSaved:",
    path
)