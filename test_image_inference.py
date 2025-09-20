import sys
from pathlib import Path
import cv2
import torch
import numpy as np
import matplotlib.pyplot as plt

# Add the parent directory of 'ultralytics' to sys.path
sys.path.insert(0, str(Path(__file__).parent))

from ultralytics.ultralytics.nn.tasks import yaml_model_load, parse_model

if __name__ == "__main__":
    # Load the YAML config
    yaml_path = "custom_model.yaml"
    model_dict = yaml_model_load(yaml_path)

    # Build the model
    model, _ = parse_model(model_dict, ch=3, verbose=True)
    print(model)

    # Load and preprocess image
    img_path = "E:/ayon/New_model/img.jpg"  # Change to your test image path
    img = cv2.imread(img_path)
    if img is None:
        raise FileNotFoundError(f"Image not found: {img_path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(img, (640, 640))  # Adjust size as needed
    img_tensor = torch.from_numpy(img_resized).float().permute(2, 0, 1) / 255.0
    img_tensor = img_tensor.unsqueeze(0)  # Add batch dimension

    # Pass through model
    with torch.no_grad():
        output = model(img_tensor)

    # Show output (for demonstration, just show input image)
    plt.imshow(img_resized)
    plt.title("Input Image")
    plt.axis("off")
    plt.show()

    # If output is a tensor, print its shape
    if isinstance(output, torch.Tensor):
        print("Model output shape:", output.shape)
    else:
        print("Model output:", output)
