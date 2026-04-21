import json
from tokenizer import align_labels_with_tokens
from utils import get_label_map
from transformers import BertTokenizerFast

tokenizer = BertTokenizerFast.from_pretrained("bert-base-uncased")
label_map = get_label_map()

def load_raw_dataset(path):
    with open(path) as f:
        lines = f.read().strip().split("\n\n")
    
    dataset = []
    for example in lines:
        token_line, label_line = example.strip().split("\n")
        tokens = token_line.strip().split()
        labels = label_line.strip().split()
        dataset.append((tokens, labels))
    
    return dataset

def convert_to_features(dataset):
    features = []
    for tokens, labels in dataset:
        encoding, aligned_labels = align_labels_with_tokens(tokens, labels)
        input_ids = encoding["input_ids"]
        attention_mask = encoding["attention_mask"]
        label_ids = [label_map[label] for label in aligned_labels]

        features.append({
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": label_ids
        })
    return features

def preprocess_and_save():
    train_raw = load_raw_dataset("data/train_raw.txt")
    val_raw = load_raw_dataset("data/val_raw.txt")

    train_features = convert_to_features(train_raw)
    val_features = convert_to_features(val_raw)

    with open("data/train.json", "w") as f:
        json.dump(train_features, f, indent=2)
    with open("data/val.json", "w") as f:
        json.dump(val_features, f, indent=2)

if __name__ == "__main__":
    preprocess_and_save()
