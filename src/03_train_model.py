import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

# -----------------------
# load processed data
# -----------------------

df = pd.read_csv(
    "data/processed/cloud_logs_processed.csv"
)

print("\nLoaded:")
print(df.shape)

# -----------------------
# features / target
# -----------------------

X = df.drop(
    columns=["incident"]
)

y = df["incident"]

# -----------------------
# sequence creation
# -----------------------

sequence_length = 5

X_sequences = []
y_sequences = []

for i in range(
    len(X) - sequence_length
):

    X_sequences.append(
        X.iloc[
            i:i+sequence_length
        ].values
    )

    y_sequences.append(
        y.iloc[
            i+sequence_length
        ]
    )

X = np.array(
    X_sequences
)

y = np.array(
    y_sequences
)

print("\nSequence Shape:")
print(X.shape)

# -----------------------
# split
# -----------------------

X_train, X_test, y_train, y_test = (
    train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )
)

# -----------------------
# build model
# -----------------------

model = Sequential()

model.add(
    LSTM(
        128,
        input_shape=(
            sequence_length,
            X.shape[2]
        )
    )
)

model.add(
    Dropout(0.3)
)

model.add(
    Dense(
        64,
        activation="relu"
    )
)
model.add(
    Dense(
        16,
        activation="relu"
    )
)
model.add(
    Dense(
        1,
        activation="sigmoid"
    )
)

# -----------------------
# compile
# -----------------------

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# -----------------------
# train
# -----------------------

history = model.fit(
    X_train,
    y_train,
    epochs=15,
    batch_size=32,
    validation_split=0.2,
    callbacks=[
        EarlyStopping(
            patience=3,
            restore_best_weights=True
        )
    ]
)

# -----------------------
# evaluate
# -----------------------

loss, accuracy = (
    model.evaluate(
        X_test,
        y_test
    )
)

print("\nLoss:", loss)
print(
    "Accuracy:",
    round(
        accuracy*100,
        2
    ),
    "%"
)

# -----------------------
# save model
# -----------------------

model.save(
    "models/incident_lstm.keras"
)

print(
"\nModel Saved"
)