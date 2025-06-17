# model.py

import torch
import torch.nn as nn
from transformers import BertModel, ViTModel

class MultimodalPickPlaceModel(nn.Module):
    def __init__(self):
        super(MultimodalPickPlaceModel, self).__init__()

        # Load pre-trained ViT for image encoding
        self.vit = ViTModel.from_pretrained("google/vit-base-patch16-224-in21k")

        # Load pre-trained BERT for text encoding
        self.bert = BertModel.from_pretrained("bert-base-uncased")

        # Freeze both encoders for now (no fine-tuning)
        for param in self.vit.parameters():
            param.requires_grad = False

        for param in self.bert.parameters():
            param.requires_grad = False

        # Get dimensions of the last hidden layers
        vit_output_dim = self.vit.config.hidden_size      # 768
        bert_output_dim = self.bert.config.hidden_size    # 768

        # Fusion + Regression head
        self.fc = nn.Sequential(
            nn.Linear(vit_output_dim + bert_output_dim, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, 4)  # Output: [pick_x, pick_y, place_x, place_y]
        )

    def forward(self, image, input_ids, attention_mask):
        """
        image: shape [B, 3, 224, 224]
        input_ids: shape [B, seq_len]
        attention_mask: shape [B, seq_len]
        """

        # Encode image
        image_outputs = self.vit(pixel_values=image)
        image_embedding = image_outputs.pooler_output  # shape: [B, 768]

        # Encode text
        text_outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        text_embedding = text_outputs.pooler_output  # shape: [B, 768]

        # Fuse
        combined = torch.cat((image_embedding, text_embedding), dim=1)  # shape: [B, 1536]

        # Predict coordinates
        coords = self.fc(combined)  # shape: [B, 4]

        return coords