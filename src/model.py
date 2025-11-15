import os
import numpy as np

from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical

from config import actions, DATA_PATH, sequence_length

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

# Preprocessing
label_map = {label: num for num, label in enumerate(actions)}

sequences, labels = [], []

for action in actions:
    action_path = os.path.join(DATA_PATH, action)
    for sequence in np.array(os.listdir(action_path)).astype(int):
        window = []
        for frame_num in range(sequence_length):
            res = np.load(os.path.join(action_path, str(sequence), f"{frame_num}.npy"))
            window.append(res)
        sequences.append(window)
        labels.append(label_map[action])

X = np.array(sequences)
y = to_categorical(labels).astype(int)

print("X shape:", X.shape)
print("y shape:", y.shape)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.05, shuffle=True
)

print("X_train:", X_train.shape)
print("X_test :", X_test.shape)
print("y_train:", y_train.shape)
print("y_test :", y_test.shape)

# Build model
model = Sequential()

# LSTM 1
model.add(
    LSTM(
        64,
        return_sequences=True,
        activation="relu",
        input_shape=(sequence_length, 1662),
    )
)
model.add(Dropout(0.3))

# LSTM 2
model.add(LSTM(32, return_sequences=False, activation="relu"))
model.add(Dropout(0.3))

# Dense
model.add(Dense(32, activation="relu"))
model.add(Dense(actions.shape[0], activation="softmax"))

model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["categorical_accuracy"],
)

model.summary()

# Train model
es = EarlyStopping(
    monitor="val_loss",
    patience=10,
    restore_best_weights=True,
)

history = model.fit(
    X_train,
    y_train,
    epochs=80,
    batch_size=16,
    validation_split=0.1,
    callbacks=[es],
    verbose=1,
)

# Evaluate + Save model
test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
print("Test accuracy:", test_acc)

model.save("model/action.h5")
print("Model saved to action.h5")

# Prediction
res = model.predict(X_test)
print("Sample pred class :", actions[np.argmax(res[0])])
print("Sample true class :", actions[np.argmax(y_test[0])])