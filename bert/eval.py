from train import NERDataset
from transformers import BertForTokenClassification, BertTokenizerFast
from utils import get_id2label
import torch

def evaluate():
    model = BertForTokenClassification.from_pretrained("./bert-ner-output/checkpoint-300")  # adjust path if needed
    tokenizer = BertTokenizerFast.from_pretrained("bert-base-uncased")
    model.eval()

    dataset = NERDataset("data/val.json")

    for i in range(5):
        sample = dataset[i]
        with torch.no_grad():
            outputs = model(
                input_ids=sample["input_ids"].unsqueeze(0),
                attention_mask=sample["attention_mask"].unsqueeze(0)
            )
        preds = torch.argmax(outputs.logits, dim=-1).squeeze().tolist()
        tokens = tokenizer.convert_ids_to_tokens(sample["input_ids"])

        print("\n--- Sample", i, "---")
        for t, p, l in zip(tokens, preds, sample["labels"]):
          print(f"{t:12s} | pred: {get_id2label()[int(p)]} | true: {get_id2label()[int(l)]}")
          
if __name__ == "__main__":
    evaluate()
