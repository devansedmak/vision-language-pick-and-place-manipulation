from transformers import BertTokenizerFast, BertForTokenClassification
import torch

# Load model and tokenizer once
tokenizer = BertTokenizerFast.from_pretrained("bert-base-uncased")
model = BertForTokenClassification.from_pretrained("./bert-ner-output/checkpoint-300")  # adjust as needed
model.eval()

label_map = {
    0: 'O',
    1: 'B-OBJ',
    2: 'I-OBJ',
    3: 'B-REL',
    4: 'I-REL',
    5: 'B-TGT',
    6: 'I-TGT'
}

def extract_queries_from_instruction(text_instruction: str):
    # Tokenize
    encoding = tokenizer(text_instruction, return_tensors="pt", return_offsets_mapping=True, return_attention_mask=True, truncation=True)
    tokens = tokenizer.convert_ids_to_tokens(encoding["input_ids"][0])
    
    with torch.no_grad():
        output = model(
            input_ids=encoding["input_ids"],
            attention_mask=encoding["attention_mask"]
        )
        
    predictions = torch.argmax(output.logits, dim=2)[0].tolist()

    obj_tokens = []
    rel_tokens = []
    tgt_tokens = []

    current_label = None
    current_phrase = []

    def flush_current():
        nonlocal current_label, current_phrase
        if current_label == "OBJ" and current_phrase:
            obj_tokens.append(" ".join(current_phrase))
        elif current_label == "REL" and current_phrase:
            rel_tokens.append(" ".join(current_phrase))
        elif current_label == "TGT" and current_phrase:
            tgt_tokens.append(" ".join(current_phrase))
        current_label = None
        current_phrase = []

    for token, label_id in zip(tokens, predictions):
        label = label_map[label_id]

        if label == "O":
            flush_current()
            continue

        prefix, tag = label.split("-")

        if prefix == "B":
            flush_current()
            current_label = tag
            current_phrase = [token]
        elif prefix == "I" and tag == current_label:
            current_phrase.append(token)
        else:
            flush_current()

    flush_current()  # flush leftovers

    # Clean subword tokens like 'red', '##block' → 'red block'
    def clean_phrase(phrase):
        return phrase.replace(" ##", "").replace("##", "")

    obj_query = clean_phrase(obj_tokens[0]) if obj_tokens else ""
    rel_query = clean_phrase(rel_tokens[0]) if rel_tokens else ""
    tgt_query = clean_phrase(tgt_tokens[0]) if tgt_tokens else ""

    return obj_query, rel_query, tgt_query