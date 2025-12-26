import os
import torch
import torch.nn.functional as F
from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
from torchvision import transforms
import shutil

# -------------------------
# App
# -------------------------
app = FastAPI()

# Allow frontend access (IMPORTANT)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

UPLOAD_DIR = "static/uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -------------------------
# Model definitions (MUST MATCH TRAINING)
# -------------------------
class Generator(torch.nn.Module):
    def __init__(self, latent_dim=100):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(latent_dim, 512),
            torch.nn.ReLU(),
            torch.nn.Linear(512, 3 * 64 * 64),
            torch.nn.Tanh()
        )

    def forward(self, z):
        return self.net(z).view(-1, 3, 64, 64)


class Discriminator(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Flatten(),
            torch.nn.Linear(3 * 64 * 64, 512),
            torch.nn.LeakyReLU(0.2),
            torch.nn.Linear(512, 1),
            torch.nn.Sigmoid()
        )

    def forward(self, img):
        return self.net(img)


# -------------------------
# Load trained model
# -------------------------
latent_dim = 100
G = Generator(latent_dim).to(device)
D = Discriminator().to(device)

checkpoint = torch.load("gan_deepfake_detector.pth", map_location=device)
G.load_state_dict(checkpoint["generator_state"])
D.load_state_dict(checkpoint["discriminator_state"])
threshold = checkpoint["threshold"]

G.eval()
D.eval()

# -------------------------
# Transform
# -------------------------
transform = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.ToTensor(),
    transforms.Normalize([0.5]*3, [0.5]*3)
])

# -------------------------
# Reconstruction error
# -------------------------
def reconstruction_error(image, steps=150, lr=0.01):
    image = image.unsqueeze(0).to(device)
    z = torch.randn(1, latent_dim, requires_grad=True, device=device)
    optimizer_z = torch.optim.Adam([z], lr=lr)

    for _ in range(steps):
        optimizer_z.zero_grad()
        generated = G(z)
        loss = F.mse_loss(generated, image)
        loss.backward()
        optimizer_z.step()

    return loss.item()


def detect_image(image_path):
    img = Image.open(image_path).convert("RGB")
    img = transform(img).to(device)

    err = reconstruction_error(img)

    label = "Fake" if err > threshold else "Real"
    return label, err


# ------------------------- 
# API Endpoint
# -------------------------
@app.post("/detect")
async def detect(file: UploadFile = File(...)):
    file_path = os.path.join(UPLOAD_DIR, file.filename)

    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    label, error = detect_image(file_path)

    return {
        "prediction": label,
        "reconstruction_error": error
    }
