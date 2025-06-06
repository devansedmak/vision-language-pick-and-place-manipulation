import random

COLORS = {
    "red": (1, 0, 0),
    "green": (0, 1, 0),
    "blue": (0, 0, 1),
}

GRID_NAMES = [
    ("top-left", (-0.1, 0.1)),
    ("top-middle", (0.0, 0.1)),
    ("top-right", (0.1, 0.1)),
    ("center-left", (-0.1, 0.0)),
    ("center", (0.0, 0.0)),
    ("center-right", (0.1, 0.0)),
    ("bottom-left", (-0.1, -0.1)),
    ("bottom-middle", (0.0, -0.1)),
    ("bottom-right", (0.1, -0.1))
]

def generate_instruction(obj_color: str, pick_pos, place_name: str, place_pos):
    """Generate text like 'Move the red cube to top-left corner'"""
    return f"Move the {obj_color} cube to the {place_name} cell."
