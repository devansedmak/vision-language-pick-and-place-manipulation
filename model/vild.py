# vild.py
import torch
from PIL import Image
import numpy as np
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../GroundingDINO")))
from groundingdino.util.inference import load_model, load_image, predict
from torchvision.ops import box_convert, nms

class ViLDDetector:
    def __init__(self, config_path="GroundingDINO/groundingdino/config/GroundingDINO_SwinT_OGC.py",
    checkpoint_path="GroundingDINO/groundingdino/weights/groundingdino_swint_ogc.pth", device=None, box_thresh=0.35, text_thresh=0.25, nms_iou_thresh=0.5):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = load_model(config_path, checkpoint_path, device=self.device)
        self.box_thresh = box_thresh
        self.text_thresh = text_thresh
        self.nms_iou_thresh = nms_iou_thresh

    def infer(self, image: Image.Image, queries: list[str]):
        # Preprocess image
        img_src, img_tensor = load_image(image)  # returns np.array, torch.Tensor

        # Build caption string: separate each query with a period
        caption = ". ".join(queries) + "."

        # Predict boxes, logits, and phrases
        boxes, logits, phrases = predict(
            model=self.model,
            image=img_tensor,
            caption=caption,
            box_threshold=self.box_thresh,
            text_threshold=self.text_thresh,
            device=self.device
        )

        # Convert normalized [cx, cy, w, h] to pixel [x0,y0,x1,y1]
        h, w = img_src.shape[:2]
        abs_boxes = boxes * torch.tensor([w, h, w, h])
        xyxy = box_convert(abs_boxes, in_fmt="cxcywh", out_fmt="xyxy")

        # Apply NMS to remove overlapping boxes
        keep_indices = nms(xyxy, logits, self.nms_iou_thresh)
        filtered_boxes = xyxy[keep_indices]
        filtered_logits = logits[keep_indices]
        filtered_phrases = [phrases[i] for i in keep_indices]

        # Compute box centers for filtered boxes
        centers = []
        for (x0, y0, x1, y1), phrase in zip(filtered_boxes, filtered_phrases):
            cx, cy = float((x0 + x1) / 2), float((y0 + y1) / 2)
            centers.append({'phrase': phrase, 'center': (cx, cy)})

        return centers
