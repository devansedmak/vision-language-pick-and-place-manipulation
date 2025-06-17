import torch
from torch.utils.data import DataLoader
from torch import nn, optim

from dataset.dataset import PickPlaceDataset
from model.model import MultimodalPickPlaceModel
from sklearn.model_selection import train_test_split
from torch.utils.data import Subset

import os

data_dir = 'data'  # folder containing .png and .json files
batch_size = 10
num_epochs = 10
lr = 1e-4

# Load full dataset
full_dataset = PickPlaceDataset(data_dir)

# Split into train/test using indices
indices = list(range(len(full_dataset)))
train_indices, test_indices = train_test_split(indices, test_size=0.2, random_state=42)

train_dataset = Subset(full_dataset, train_indices)
test_dataset = Subset(full_dataset, test_indices)

# Create loaders
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

model = MultimodalPickPlaceModel()
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=lr)

# Step 4: Training Loop
for epoch in range(num_epochs):
    model.train()
    epoch_loss = 0.0

    for batch in train_loader:
        images = batch['image']  # shape: [B, 3, H, W]
        input_ids = batch['input_ids']
        attention_mask = batch['attention_mask']
        targets = batch['target']  # shape: [B, 4]

        optimizer.zero_grad()

        outputs = model(images, input_ids, attention_mask)  # shape: [B, 4]
        loss = criterion(outputs, targets*10)
        loss.backward()
        optimizer.step()

        epoch_loss += loss.item()

    avg_loss = epoch_loss / len(train_loader)
    print(f"Epoch {epoch+1}: Loss = {avg_loss:.4f}")

    # Evaluate every epoch (optional)
    model.eval()
    preds, gts = [], []
    with torch.no_grad():
        for batch in test_loader:
            image = batch['image']
            input_ids = batch['input_ids']
            attention_mask = batch['attention_mask']
            pick_place = batch['target']
            pick_place = pick_place * 10  # Scale back to original range

            output = model(image, input_ids, attention_mask)
            preds.append(output.cpu())
            gts.append(pick_place.cpu())

    preds = torch.cat(preds, dim=0).numpy()
    gts = torch.cat(gts, dim=0).numpy()

    mse = ((preds - gts) ** 2).mean()
    rmse = mse ** 0.5
    print(f"Epoch {epoch+1} - MSE on Test: {mse:.4f} - RMSE on Test: {rmse:.4f}")

# Save model after training
save_path = 'model.pt'
torch.save(model.state_dict(), save_path)
print(f"Model saved to {save_path}")

