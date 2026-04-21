# generator.py
from typing import List, Tuple

OBJECTS = ["red block", "blue block", "green block"]
RELATIONS = [
    "in front of",
    "behind",
    "on top of",
    "to the left of",
    "to the right of"
]

TEMPLATES_TRAIN = [
    "Put the {obj} {rel} the {tgt}",
    "Place the {obj} {rel} the {tgt}",
    "Move the {obj} so it is {rel} the {tgt}",
    "Can you put the {obj} {rel} the {tgt}",
    "Please place the {obj} just {rel} the {tgt}"
]

TEMPLATES_VAL = [
    "Make sure the {obj} is {rel} the {tgt}",
    "Move the {obj} to be {rel} the {tgt}"
]

def generate_instruction(template: str, obj: str, rel: str, tgt: str) -> Tuple[List[str], List[str]]:
    sentence = template.format(obj=obj, rel=rel, tgt=tgt)
    tokens = sentence.split()
    labels = []
    found_obj = False
    found_rel = False
    found_tgt = False
    obj_tokens = obj.split()
    rel_tokens = rel.split()
    tgt_tokens = tgt.split()

    i = 0
    while i < len(tokens):
        if tokens[i:i+len(obj_tokens)] == obj_tokens and not found_obj:
            labels.extend(["B-OBJ"] + ["I-OBJ"] * (len(obj_tokens) - 1))
            i += len(obj_tokens)
            found_obj = True
        elif tokens[i:i+len(rel_tokens)] == rel_tokens and not found_rel:
            labels.extend(["B-REL"] + ["I-REL"] * (len(rel_tokens) - 1))
            i += len(rel_tokens)
            found_rel = True
        elif tokens[i:i+len(tgt_tokens)] == tgt_tokens and not found_tgt:
            labels.extend(["B-TGT"] + ["I-TGT"] * (len(tgt_tokens) - 1))
            i += len(tgt_tokens)
            found_tgt = True
        else:
            labels.append("O")
            i += 1

    return tokens, labels

def generate_data_by_templates(templates: List[str]) -> List[Tuple[List[str], List[str]]]:
    dataset = []
    for template in templates:
        for obj in OBJECTS:
            for tgt in [x for x in OBJECTS if x != obj]:
                for rel in RELATIONS:
                    tokens, labels = generate_instruction(template, obj, rel, tgt)
                    dataset.append((tokens, labels))
    return dataset
