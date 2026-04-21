# train.py
import json
from transformers import BertForTokenClassification, Trainer, TrainingArguments, DataCollatorForTokenClassification
from transformers import BertTokenizerFast
from torch.utils.data import Dataset
from utils import get_id2label
import torch
from sklearn.metrics import classification_report

def compute_metrics(p):
    predictions, labels = p
    preds = predictions.argmax(-1)

    true_labels = []
    true_preds = []

    for pred, label in zip(preds, labels):
        for p_i, l_i in zip(pred, label):
            if l_i != -100:
                true_labels.append(l_i)
                true_preds.append(p_i)

    from sklearn.metrics import accuracy_score, f1_score
    return {
        "accuracy": accuracy_score(true_labels, true_preds),
        "f1": f1_score(true_labels, true_preds, average="macro"),
    }

class NERDataset(Dataset):
    def __init__(self, path):
        with open(path) as f:
            data = json.load(f)
        self.data = data

    def __getitem__(self, idx):
        item = self.data[idx]
        return {
            "input_ids": torch.tensor(item["input_ids"]),
            "attention_mask": torch.tensor(item["attention_mask"]),
            "labels": torch.tensor(item["labels"])
        }

    def __len__(self):
        return len(self.data)

def freeze_all_bert_layers(model):
    for param in model.bert.parameters():
        param.requires_grad = False

def unfreeze_last_n_layers(model, n: int):
    # Unfreeze the last `n` encoder layers
    for layer in model.bert.encoder.layer[-n:]:
        for param in layer.parameters():
            param.requires_grad = True

    # Only unfreeze the pooler if it exists
    if model.bert.pooler is not None:
        for param in model.bert.pooler.parameters():
            param.requires_grad = True


def train(unfreeze_n_layers=0):
    model = BertForTokenClassification.from_pretrained(
        "bert-base-uncased",
        num_labels=7,
        id2label=get_id2label()
    )

    # Freeze all BERT layers
    freeze_all_bert_layers(model)

    # Optionally unfreeze last `n` layers
    if unfreeze_n_layers > 0:
        unfreeze_last_n_layers(model, unfreeze_n_layers)

    train_dataset = NERDataset("data/train.json")
    val_dataset = NERDataset("data/val.json")

    args = TrainingArguments(
        output_dir="./bert-ner-output",
        eval_strategy="epoch",  # Will error if transformers is outdated
        learning_rate=3e-5,
        per_device_train_batch_size=5,
        per_device_eval_batch_size=5,
        num_train_epochs=10,
        weight_decay=0.01,
        logging_dir="./logs",
        logging_steps=10,
        save_total_limit=2
    )

    tokenizer = BertTokenizerFast.from_pretrained("bert-base-uncased")

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        tokenizer=tokenizer,
        data_collator=DataCollatorForTokenClassification(tokenizer),
        compute_metrics=compute_metrics,
    )

    trainer.train()

if __name__ == "__main__":
    train(unfreeze_n_layers=2)
