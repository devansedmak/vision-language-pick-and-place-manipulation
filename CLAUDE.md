# Vision-Language Pick-and-Place Manipulation

## Descrizione
Progetto DL: sistema robotico di pick-and-place guidato da linguaggio naturale.
Pipeline: **BERT NER** (estrazione entità) → **GroundingDINO** (detection visiva) → **PyBullet** (simulazione Franka Panda).

Repo: https://github.com/devansedmak/vision-language-pick-and-place-manipulation

## Stack
- HuggingFace Transformers — BERT fine-tuning per NER (token classification)
- GroundingDINO — open-vocabulary object detection
- PyBullet — simulazione fisica, robot Franka Panda
- PyTorch (backend HuggingFace)

## Ambiente
```bash
conda activate vlm-robot
```

## Struttura progetto
```
bert/          — training e evaluation BERT NER
model/         — GroundingDINO wrapper (vild.py, vild_test.py)
simulation/    — PyBullet: robot, oggetti, simulatore
vision/        — camera top-down, conversione pixel→world
data/          — dataset NER (train/val JSON e raw txt)
GroundingDINO/ — libreria esterna (non modificare)
inference.py   — estrazione entità da istruzione testuale
main.py        — orchestratore pipeline completa
config.py      — parametri globali (griglia, camera, robot)
```

## Pipeline
```
Istruzione testuale
    ↓  [BERT NER - inference.py]
obj_query, relation, tgt_query
    ↓  [GroundingDINO - model/vild.py]
pixel center (cx, cy) per ogni oggetto
    ↓  [pixel_to_world - vision/utils.py]
coordinate world (x, y)
    ↓  [apply_relation_offset - bert/utils.py]
pick_pos, place_pos corretti
    ↓  [FrankaPickPlace - simulation/robot.py]
pick-and-place in PyBullet
```

## Comandi frequenti
```bash
conda activate vlm-robot
python main.py              # esegui pipeline completa
python model/vild_test.py   # test GroundingDINO su scene.png
python bert/train.py        # (ri)addestra BERT NER
python bert/eval.py         # valuta checkpoint NER
```

## Flusso git
- Branch di sviluppo: `experimental`
- Branch stabile: `main`
- Commit frequenti su `experimental`, push e PR su `main` solo a progetto stabile

## Bug noti (da fixare)
- `main.py` righe 109-110: z-coordinate hardcodato a 0 invece di `TABLE_HEIGHT + OBJECT_SIZE/2`
- `vision/utils.py`: workspace_size=0.575m da verificare rispetto alla griglia 3×3 reale
