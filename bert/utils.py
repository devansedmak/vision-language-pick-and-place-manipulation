LABELS = [
    "O", "B-OBJ", "I-OBJ",
    "B-REL", "I-REL",
    "B-TGT", "I-TGT"
]

def get_label_map():
    return {label: i for i, label in enumerate(LABELS)}

def get_id2label():
    return {i: label for i, label in enumerate(LABELS)}

import numpy as np

RELATION_OFFSETS = {
    "in front of":    np.array([0.0, -0.1, 0.0]),  # -Y
    "behind":         np.array([0.0, 0.1,  0.0]),  # +Y
    "to the left of": np.array([-0.1, 0.0, 0.0]),  # -X
    "to the right of":np.array([0.1, 0.0, 0.0]),   # +X
    "on top of":      np.array([0.0, 0.0, 0.05]),   # +Z
    "inside":         np.array([0.0, 0.0, 0.05])    # also +Z (for visual placement)
}

def apply_relation_offset(target_coords, relation):
    """
    Parameters:
        target_coords: np.array of shape (3,) → [x, y, z]
        relation: str → one of the predefined relations
    Returns:
        new_coords: np.array of shape (3,) → adjusted coordinates
    """
    if relation not in RELATION_OFFSETS:
        raise ValueError(f"Unknown relation: {relation}")

    offset = RELATION_OFFSETS[relation]
    return target_coords + offset
