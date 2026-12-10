
import os
import json


def save_training_history(history, filename):
    """
    Save accuracy and loss values from model training.
    """

    project_dir = os.path.dirname(
        os.path.dirname(os.path.abspath(__file__))
    )

    history_dir = os.path.join(project_dir, "model_histories")
    os.makedirs(history_dir, exist_ok=True)

    history_path = os.path.join(history_dir, filename)

    history_data = {
        key: [float(value) for value in values]
        for key, values in history.history.items()
    }

    with open(history_path, "w") as file:
        json.dump(history_data, file, indent=4)

    print(f"Training history saved: {history_path}")
