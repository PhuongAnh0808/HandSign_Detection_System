import os
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import train_test_split

from src.config import actions, DATA_PATH, sequence_length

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

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.05, shuffle=True
)

model = load_model("model/action.h5")
print("Loaded model successfully!")

# Predict
res = model.predict(X_test)

# Check distribution
count = {a: 0 for a in actions}

for i in range(len(X_test)):
    pred = actions[np.argmax(res[i])]
    count[pred] += 1

print("\n=== Prediction distribution on X_test ===")
print(count)

# Show true label
true_count = {a: 0 for a in actions}

for i in range(len(X_test)):
    truth = actions[np.argmax(y_test[i])]
    true_count[truth] += 1

print("\n=== Ground Truth distribution on X_test ===")
print(true_count)