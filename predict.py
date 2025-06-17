import torch
from dataset.dataset import PickPlaceDataset  # your dataset class
from model.model import MultimodalPickPlaceModel  # your model class

def main():
    # Paths and parameters
    model_path = 'model.pt'  # path to your saved model weights
    data_dir = 'data'  # folder with images and jsons

    dataset = PickPlaceDataset(data_dir, image_size=224)

    # Load model and weights
    model = MultimodalPickPlaceModel()
    model.load_state_dict(torch.load(model_path))
    model.eval()

    # Pick one sample (e.g. the first)
    sample = dataset[0]

    # Prepare inputs
    image = sample['image'].unsqueeze(0)  # add batch dim
    input_ids = sample['input_ids'].unsqueeze(0)
    attention_mask = sample['attention_mask'].unsqueeze(0)

    # Inference
    with torch.no_grad():
        output = model(image, input_ids, attention_mask)

    # Output is normalized coords (if you normalized in training)
    coords = output.squeeze(0).cpu().numpy()/10

    print(f"Predicted pick and place coordinates: {coords}, Target: {sample['target'].numpy()}")

if __name__ == '__main__':
    main()
