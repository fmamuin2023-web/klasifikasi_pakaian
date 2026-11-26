import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
import gradio as gr
from torchvision import transforms

# 1. Definisikan kembali arsitektur model kustom sesuai saat UTS
class CustomCNN(nn.Module):
    def __init__(self, num_classes=5, use_batchnorm=True, use_dropout=True):
        super(CustomCNN, self).__init__()
        self.use_batchnorm = use_batchnorm
        self.use_dropout = use_dropout
        self.conv1 = nn.Conv2d(in_channels=3, out_channels=16, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(16) if use_batchnorm else nn.Identity()
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        self.conv2 = nn.Conv2d(in_channels=16, out_channels=32, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(32) if use_batchnorm else nn.Identity()
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        self.conv3 = nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(64) if use_batchnorm else nn.Identity()
        self.relu3 = nn.ReLU()
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(64 * 8 * 8, 128)
        self.relu_fc = nn.ReLU()
        self.dropout = nn.Dropout(p=0.5) if use_dropout else nn.Identity()
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x):
        x = self.pool1(self.relu1(self.bn1(self.conv1(x))))
        x = self.pool2(self.relu2(self.bn2(self.conv2(x))))
        x = self.pool3(self.relu3(self.bn3(self.conv3(x))))
        x = self.flatten(x)
        x = self.dropout(self.relu_fc(self.fc1(x)))
        x = self.fc2(x)
        return x

# 2. Setup Device, Kelas, & Transformasi
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
classes = ['DASTER', 'KAOS', 'KAOS POLO', 'KEMEJA LENGAN PANJANG', 'OUTER JAS']

val_test_transform = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# 3. Load Model
model = CustomCNN(num_classes=5, use_batchnorm=True, use_dropout=True).to(device)
if os.path.exists('model_pakaian_best.pt'):
    model.load_state_dict(torch.load('model_pakaian_best.pt', map_location=device))
    print("Berhasil memuat bobot model model_pakaian_best.pt")
model.eval()

def predict_image(img):
    if img is None:
        return "Silakan unggah gambar terlebih dahulu."
    
    # Gradio mengirim gambar sebagai numpy array
    img_pil = Image.fromarray(img.astype('uint8'), 'RGB')
    tensor_img = val_test_transform(img_pil).unsqueeze(0).to(device)
    
    with torch.no_grad():
        outputs = model(tensor_img)
        probabilities = F.softmax(outputs, dim=1)[0]
    
    result = {classes[i]: float(probabilities[i]) for i in range(len(classes))}
    return result

# Antarmuka Gradio
demo = gr.Interface(
    fn=predict_image,
    inputs=gr.Image(),
    outputs=gr.Label(num_top_classes=5),
    title="Aplikasi Klasifikasi Pakaian UTS - Ferry Muhammad",
    description="Demo Aplikasi Klasifikasi 5 Jenis Pakaian yang di-deploy di Google Cloud Run."
)

if __name__ == '__main__':
    # Cloud Run menyediakan PORT lewat environment variable
    port = int(os.environ.get('PORT', 8080))
    # Jalankan Gradio di host 0.0.0.0 dengan port dari environment
    demo.launch(server_name="0.0.0.0", server_port=port)