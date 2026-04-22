# Vision-Language Pick-and-Place Manipulation

A robotics pipeline that takes a natural language instruction, identifies the objects in the scene using a vision model, and executes a pick-and-place task with a simulated Franka Panda arm.

**Pipeline:** BERT NER → GroundingDINO → PyBullet Franka Panda

For a full overview of the project, see [Deep Learning Project.pptx](Deep%20Learning%20Project.pptx).

---

## How it works

```
Natural language instruction
         │
         ▼
  [BERT NER - inference.py]
  Extracts: object, relation, target
         │
         ▼
  [Top-down camera - vision/camera.py]
  Captures 224×224 RGB image of scene
         │
         ▼
  [GroundingDINO - model/detector.py]
  Detects object and target → pixel centers (cx, cy)
         │
         ▼
  [pixel_to_world - vision/utils.py]
  Converts pixels → world coordinates (x, y)
         │
         ▼
  [apply_relation_offset - bert/utils.py]
  Applies spatial offset based on relation
         │
         ▼
  [FrankaPickPlace - simulation/robot.py]
  IK + motion control → pick and place
```

### Stage 1 — BERT NER

A `bert-base-uncased` model fine-tuned for token classification with 7 labels:

| Label | Meaning |
|-------|---------|
| `O` | Not an entity |
| `B-OBJ` / `I-OBJ` | Object to pick up |
| `B-REL` / `I-REL` | Spatial relation |
| `B-TGT` / `I-TGT` | Target reference object |

Example: `"Put the red block to the left of the blue block"` → `obj="red block"`, `rel="to the left of"`, `tgt="blue block"`

### Stage 2 — GroundingDINO

Open-vocabulary object detector. Receives a text query per object and returns bounding boxes with confidence scores. NMS is applied to filter duplicate detections. The center pixel `(cx, cy)` of each box is used for localization.

Supported queries: any free-form text description of an object visible in the scene.

### Stage 3 — Coordinate conversion

The camera is positioned top-down at height `0.5 m` with `60° FOV`, producing a `224×224` image. Pixel `(cx, cy)` maps to world `(x, y)`.

### Stage 4 — Relation offset

The spatial relation extracted by BERT is applied as a fixed offset to the target's world coordinates before placing:

| Relation | Offset |
|----------|--------|
| `in front of` | `(0, -0.1, 0)` |
| `behind` | `(0, +0.1, 0)` |
| `to the left of` | `(-0.1, 0, 0)` |
| `to the right of` | `(+0.1, 0, 0)` |
| `on top of` | `(0, 0, +0.05)` |
| `inside` | `(0, 0, +0.05)` |

### Stage 5 — Pick and place

The Franka Panda arm (`panda.urdf`) is controlled via PyBullet's `calculateInverseKinematics`. The motion sequence is:

1. Move to approach height above pick position
2. Open gripper
3. Lower to grasp height (object center)
4. Close gripper
5. Lift to approach height
6. Move to approach height above place position
7. Lower to place height
8. Open gripper
9. Retract

---

## Repository structure

```
├── Deep Learning Project.pptx   # Project presentation (full detail)
├── main.py                  # Pipeline orchestrator
├── inference.py             # BERT NER inference entry point
├── config.py                # Global parameters (grid, camera, robot)
│
├── bert/
│   ├── generator.py         # Synthetic dataset generation from templates
│   ├── dataset_builder.py   # Builds and saves raw train/val splits
│   ├── preprocessor.py      # Tokenizes raw data and aligns NER labels
│   ├── tokenizer.py         # BERT tokenizer + label alignment logic
│   ├── train.py             # Fine-tuning with HuggingFace Trainer
│   ├── eval.py              # Per-sample evaluation on validation set
│   └── utils.py             # Label maps and relation offset table
│
├── model/
│   ├── detector.py          # GroundingDINO wrapper (Detector class)
│   └── detector_test.py     # Standalone detection test with visualization
│
├── simulation/
│   ├── simulator.py         # PyBullet init, plane, gravity, step
│   ├── robot.py             # FrankaPickPlace: IK, motion, gripper
│   └── objects.py           # Spawn cubes, balls; grid position generation
│
├── vision/
│   ├── camera.py            # Top-down orthographic camera capture
│   └── utils.py             # pixel_to_world conversion, save_image
│
├── data/
│   ├── train_raw.txt        # Raw token/label pairs (train)
│   ├── val_raw.txt          # Raw token/label pairs (validation)
│   ├── train.json           # Tokenized features (input_ids, labels)
│   └── val.json             # Tokenized features (validation)
│
└── GroundingDINO/           # External library
    └── groundingdino/
        ├── config/
        │   └── GroundingDINO_SwinT_OGC.py
        └── weights/
            └── groundingdino_swint_ogc.pth   # (download separately)
```

---

## Installation

### Prerequisites

- Python 3.12+
- `torch`, `torchvision`, `transformers`, `pybullet`, `pybullet_data`, `Pillow`, `numpy`, `scikit-learn`
- CUDA-capable GPU recommended (GroundingDINO is slow on CPU)

### 1. Clone the repository

```bash
git clone https://github.com/devansedmak/vision-language-pick-and-place-manipulation
cd vision-language-pick-and-place-manipulation
```

### 2. Set up GroundingDINO

GroundingDINO is not included in this repo. Clone it directly into the project root:

```bash
git clone https://github.com/IDEA-Research/GroundingDINO.git
cd GroundingDINO
pip install -e .
cd ..
```

The expected path after cloning is `GroundingDINO/` at the project root.

### 3. Download GroundingDINO weights

Download the SwinT-OGC checkpoint and place it at:

```
GroundingDINO/groundingdino/weights/groundingdino_swint_ogc.pth
```

The weights directory needs to be created manually. The checkpoint can be downloaded from the [GroundingDINO releases page](https://github.com/IDEA-Research/GroundingDINO/releases).

### 4. Train the BERT NER model

The BERT checkpoint is not included in the repo. Train it from scratch (see [Train BERT NER](#train-bert-ner) below).

---

## Usage

### Run the full pipeline

```bash
python main.py
```

The simulation window opens, objects are spawned, then:
```
Setting up simulation...
Enter your instruction: Put the red block to the left of the blue block
```

The robot will detect the objects, compute positions, and execute the pick-and-place.

**Supported instruction patterns:**

```
... <object> ... <relation> ... <target> ...
```

Valid relations: `in front of`, `behind`, `to the left of`, `to the right of`, `on top of`, `inside`.

---

### Train BERT NER

Run from the `bert/` directory:

```bash
cd bert

# Step 1 — generate raw dataset
python dataset_builder.py

# Step 2 — tokenize and align labels
python preprocessor.py

# Step 3 — fine-tune
python train.py
```

The checkpoint is saved to `bert-ner-output/`. By default, `train.py` unfreezes the last 2 encoder layers and trains for 10 epochs. Adjust `unfreeze_n_layers` in `train()` to train more or fewer layers.

### Evaluate BERT

```bash
cd bert
python eval.py
```

Prints per-token predictions vs. ground truth for the first 5 validation samples.

### Test GroundingDINO standalone

```bash
cd model
python detector_test.py
```

Runs detection on `scene.png` for `["blue block", "red block", "green block"]` and displays results with bounding box centers.

---

## Configuration

All global parameters live in [config.py](config.py):

| Parameter | Default | Description |
|-----------|---------|-------------|
| `GRID_SIZE` | `(3, 3)` | Number of grid cells for object placement |
| `GRID_CELL_SIZE` | `0.1 m` | Spacing between grid positions |
| `TABLE_HEIGHT` | `0.0 m` | Z-coordinate of the table surface |
| `OBJECT_SIZE` | `0.04 m` | Cube side length (also ball diameter) |
| `CAMERA_HEIGHT` | `0.5 m` | Camera height above table |
| `CAMERA_FOV` | `60°` | Vertical field of view |
| `CAMERA_RES` | `(224, 224)` | Image resolution in pixels |
| `BASE_POSITION` | `(-0.5, 0.0, 0)` | Franka Panda base in world coordinates |

The workspace covered by the camera is `≈ 0.577 × 0.577 m` centered at the origin. The robot base is placed at `(-0.5, 0, 0)` so all 3×3 grid positions are within the arm's reach (~0.855 m max).

---

## BERT dataset details

The dataset is fully synthetic — no manual annotation required. Templates and entities:

**Objects:** `red block`, `blue block`, `green block`

**Relations:** `in front of`, `behind`, `on top of`, `to the left of`, `to the right of`

**Train templates (5):**
```
Put the {obj} {rel} the {tgt}
Place the {obj} {rel} the {tgt}
Move the {obj} so it is {rel} the {tgt}
Can you put the {obj} {rel} the {tgt}
Please place the {obj} just {rel} the {tgt}
```

**Validation templates (2):**
```
Make sure the {obj} is {rel} the {tgt}
Move the {obj} to be {rel} the {tgt}
```

Total samples: 5 templates × 3 objects × 2 remaining targets × 5 relations = **150 train**, **60 val**.