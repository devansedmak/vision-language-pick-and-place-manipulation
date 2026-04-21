# tokenizer.py
from transformers import BertTokenizerFast

tokenizer = BertTokenizerFast.from_pretrained("bert-base-uncased")

def align_labels_with_tokens(tokens, labels):
    encoding = tokenizer(tokens, is_split_into_words=True, return_offsets_mapping=True, truncation=True)
    word_ids = encoding.word_ids()
    aligned_labels = []
    previous_word_idx = None

    for word_idx in word_ids:
        if word_idx is None:
            aligned_labels.append("O")
        elif word_idx != previous_word_idx:
            aligned_labels.append(labels[word_idx])
        else:
            if labels[word_idx].startswith("B-"):
                aligned_labels.append(labels[word_idx].replace("B-", "I-"))
            else:
                aligned_labels.append(labels[word_idx])
        previous_word_idx = word_idx

    encoding.pop("offset_mapping")
    return encoding, aligned_labels
