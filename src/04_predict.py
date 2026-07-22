import numpy as np
import pandas as pd
from tensorflow.keras.models import load_model

# load model
model = load_model(
    "../models/incident_lstm.keras"
)


# load processed data
df = pd.read_csv(
    "../data/processed/cloud_logs_processed.csv"
)

# remove target
X = df.drop(
    columns=["incident"]
)

# last 5 rows
sequence_length = 5

sample = pd.read_csv("../data/sample/sample_input.csv").to_numpy()

sample = np.expand_dims(sample, axis=0)

# predict
prediction = model.predict(
    sample
)

prob = prediction[0][0]

print("\nPrediction Score:")

print(
    round(
        prob,
        4
    )
)

if prob > 0.5:
    print(
        "\nIncident Likely"
    )

else:
    print(
        "\nStable System"
    )