import pandas as pd
from sklearn.preprocessing import LabelEncoder, MinMaxScaler

# load
df = pd.read_csv(
    "data/raw/cloud_logs_raw.csv"
)

print("\nOriginal Shape:")
print(df.shape)

# -------------------
# remove duplicates
# -------------------

df = df.drop_duplicates()

# -------------------
# missing values
# -------------------

numeric_cols = [
    "cpu_usage",
    "memory_usage",
    "network_latency"
]

for col in numeric_cols:
    df[col] = df[col].fillna(
        df[col].median()
    )

# -------------------
# timestamp features
# -------------------

df["timestamp"] = pd.to_datetime(
    df["timestamp"]
)

df["hour"] = (
    df["timestamp"]
    .dt.hour
)

df["day"] = (
    df["timestamp"]
    .dt.day
)

df.drop(
    columns=["timestamp"],
    inplace=True
)

# -------------------
# encode categorical
# -------------------

encoder_error = LabelEncoder()

df["error_code"] = (
    encoder_error
    .fit_transform(
        df["error_code"]
    )
)

encoder_status = LabelEncoder()

df["status_log"] = (
    encoder_status
    .fit_transform(
        df["status_log"]
    )
)

# -------------------
# scale numeric
# -------------------

scale_cols = [
    "cpu_usage",
    "memory_usage",
    "network_latency",
    "request_count"
]

scaler = MinMaxScaler()

df[scale_cols] = scaler.fit_transform(
    df[scale_cols]
)

# -------------------
# save
# -------------------

save_path = (
"data/processed/"
"cloud_logs_processed.csv"
)

df.to_csv(
    save_path,
    index=False
)

print("\nProcessed Shape:")
print(df.shape)

print("\nSaved:")
print(save_path)

print("\nPreview:")
print(df.head())