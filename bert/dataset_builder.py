# dataset_builder.py
from generator import generate_data_by_templates, TEMPLATES_TRAIN, TEMPLATES_VAL
import os

def build_and_save_dataset():
    train_data = generate_data_by_templates(TEMPLATES_TRAIN)
    val_data = generate_data_by_templates(TEMPLATES_VAL)

    os.makedirs("data", exist_ok=True)

    def save_raw(filename, data):
        with open(filename, "w") as f:
            for tokens, labels in data:
                f.write(" ".join(tokens) + "\n")
                f.write(" ".join(labels) + "\n\n")

    save_raw("data/train_raw.txt", train_data)
    save_raw("data/val_raw.txt", val_data)

if __name__ == "__main__":
    build_and_save_dataset()
