# backend/quick_test.py — run with: python quick_test.py (server must be running)
import base64, io, requests
from torchvision import datasets, transforms
from PIL import Image

test_data = datasets.MNIST(root="./dataset", train=False, download=True)
img, label = test_data[0]  # PIL image + true label

buf = io.BytesIO()
img.save(buf, format="PNG")
b64 = base64.b64encode(buf.getvalue()).decode()

resp = requests.post("http://localhost:8000/predict", json={"image": b64, "invert": False})
print(f"True label: {label}")
print(resp.json())