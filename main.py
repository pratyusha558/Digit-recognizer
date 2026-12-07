# import tensorflow as tf

# from sklearn.metrics import (
#     classification_report,
#     confusion_matrix
# )

# import numpy as np
# import matplotlib.pyplot as plt
# import seaborn as sns

# # Load data
# (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()

# # Normalize
# x_train = x_train / 255.0
# x_test = x_test / 255.0

# # Model
# model = tf.keras.Sequential([
#     tf.keras.layers.Reshape((28, 28, 1), input_shape=(28, 28)),
#     tf.keras.layers.Conv2D(32, (3,3), activation='relu'),
#     tf.keras.layers.MaxPooling2D((2,2)),
#     tf.keras.layers.Flatten(),
#     tf.keras.layers.Dense(64, activation='relu'),
#     tf.keras.layers.Dense(10, activation='softmax')
# ])

# # Compile
# model.compile(optimizer='adam',loss='sparse_categorical_crossentropy',metrics=['accuracy'])

# # Train
# model.fit(x_train, y_train, epochs=3)

# # Evaluate
# model.evaluate(x_test, y_test)

# import numpy as np

# pred = model.predict(x_test)

# for i in range(5):
#     print("Predicted:", np.argmax(pred[i]))
#     print("Actual:", y_test[i])

# y_pred = np.argmax(pred, axis=1)

# print(classification_report(y_test, y_pred))

# cm = confusion_matrix(y_test, y_pred)

# plt.figure(figsize=(10, 8))
# sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
# plt.xlabel("Predicted")
# plt.ylabel("Actual")
# plt.title("MNIST Confusion Matrix")
# plt.show()



import tensorflow as tf
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import time
import os

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report,
    confusion_matrix
)
# 1. CREATE RESULTS FOLDER
os.makedirs("results", exist_ok=True)

(x_train, y_train), (x_test, y_test) = (
    tf.keras.datasets.mnist.load_data()
)

print("Training data:", x_train.shape)
print("Testing data:", x_test.shape)

x_train = x_train.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0

# Split training data into training and validation
x_train, x_val, y_train, y_val = train_test_split(
    x_train,
    y_train,
    test_size=0.1,
    random_state=42,
    stratify=y_train
)

print("\nAfter splitting:")
print("Training:", x_train.shape)
print("Validation:", x_val.shape)
print("Testing:", x_test.shape)

#CNN Model

def build_model(learning_rate):

    model = tf.keras.Sequential([

        tf.keras.layers.Input(shape=(28, 28)),

        tf.keras.layers.Reshape((28, 28, 1)),

        tf.keras.layers.Conv2D(
            32,
            (3, 3),
            activation="relu"
        ),

        tf.keras.layers.MaxPooling2D((2, 2)),

        tf.keras.layers.Flatten(),

        tf.keras.layers.Dense(
            64,
            activation="relu"
        ),

        tf.keras.layers.Dense(
            10,
            activation="softmax"
        )
    ])

    optimizer = tf.keras.optimizers.Adam(
        learning_rate=learning_rate
    )

    model.compile(
        optimizer=optimizer,
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model

experiments = [

    {
        "epochs": 3,
        "learning_rate": 0.001,
        "batch_size": 32
    },

    {
        "epochs": 5,
        "learning_rate": 0.001,
        "batch_size": 32
    },

    {
        "epochs": 8,
        "learning_rate": 0.001,
        "batch_size": 32
    },

    {
        "epochs": 5,
        "learning_rate": 0.0005,
        "batch_size": 32
    },

    {
        "epochs": 5,
        "learning_rate": 0.001,
        "batch_size": 64
    }]

results = []
histories = []
trained_models = []

for i, config in enumerate(experiments):

    print("\n" + "=" * 50)
    print("EXPERIMENT", i + 1)
    print("=" * 50)

    print("Configuration:", config)

    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(42)

    model = build_model(
        config["learning_rate"]
    )

    start_time = time.time()

    history = model.fit(
        x_train,
        y_train,
        epochs=config["epochs"],
        batch_size=config["batch_size"],
        validation_data=(x_val, y_val),
        verbose=1
    )

    training_time = time.time() - start_time

    best_val_accuracy = max(
        history.history["val_accuracy"]
    )

    best_val_loss = min(
        history.history["val_loss"]
    )

    results.append({

        "experiment": i + 1,
        "epochs": config["epochs"],
        "learning_rate": config["learning_rate"],
        "batch_size": config["batch_size"],
        "validation_accuracy": best_val_accuracy,
        "validation_loss": best_val_loss,
        "training_time_seconds": training_time

    })

    histories.append(history)
    trained_models.append(model)

results_df = pd.DataFrame(results)

print("\nEXPERIMENT COMPARISON")
print(results_df.to_string(index=False))

results_df.to_csv(
    "results/cnn_experiment_results.csv",
    index=False
)

plt.figure(figsize=(10, 6))

plt.bar(
    results_df["experiment"].astype(str),
    results_df["validation_accuracy"]
)

plt.xlabel("Experiment")
plt.ylabel("Best Validation Accuracy")
plt.title("CNN Hyperparameter Experiment Comparison")

plt.savefig(
    "results/validation_accuracy_comparison.png",
    dpi=300
)

plt.show()
best_index = results_df[
    "validation_accuracy"
].idxmax()

best_model = trained_models[best_index]

print("\nBest experiment:")
print(results_df.iloc[best_index])

best_model.save("results/best_cnn_model.keras")
print("\nFINAL TEST EVALUATION")

test_loss, test_accuracy = best_model.evaluate(
    x_test,
    y_test,
    verbose=0
)

print("Test Accuracy:", round(test_accuracy * 100, 2), "%")
print("Test Loss:", round(test_loss, 4))
predictions = best_model.predict(
    x_test,
    verbose=0
)

y_pred = np.argmax(
    predictions,
    axis=1
)
report = classification_report(
    y_test,
    y_pred,
    digits=4
)

print("\nCLASSIFICATION REPORT")
print(report)

with open(
    "results/classification_report.txt",
    "w"
) as file:

    file.write(report)
cm = confusion_matrix(
    y_test,
    y_pred
)

plt.figure(figsize=(10, 8))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues"
)

plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")
plt.title("MNIST Confusion Matrix")

plt.savefig(
    "results/confusion_matrix.png",
    dpi=300
)

plt.show()
wrong_indices = np.where(
    y_pred != y_test
)[0]

print("\nERROR ANALYSIS")

print(
    "Total incorrect predictions:",
    len(wrong_indices)
)

error_rate = (
    len(wrong_indices) / len(y_test)
) * 100

print("Error Rate:", round(error_rate, 2), "%")

# Class-wise error analysis

for digit in range(10):

    digit_indices = np.where(
        y_test == digit
    )[0]

    mistakes = np.sum(
        y_pred[digit_indices] != digit
    )

    print(
        f"Digit {digit}: {mistakes} errors "
        f"out of {len(digit_indices)}"
    )
plt.figure(figsize=(12, 8))

for i, index in enumerate(wrong_indices[:12]):

    plt.subplot(3, 4, i + 1)

    plt.imshow(
        x_test[index],
        cmap="gray"
    )

    plt.title(
        f"Actual: {y_test[index]}\n"
        f"Predicted: {y_pred[index]}"
    )

    plt.axis("off")

plt.tight_layout()

plt.savefig(
    "results/misclassified_examples.png",
    dpi=300
)

plt.show()

print("\nAll experiments completed!")
print("Check the results folder for saved outputs.")
