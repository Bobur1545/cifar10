import torch
from flask import Flask, render_template, request, jsonify
from torchvision import transforms
from PIL import Image
import torch.nn as nn
import os


# CNN modelini yaratish (modelni `cnn_cifar10.pth` bilan moslashtirish)
class CNN(nn.Module):
    def __init__(self):
        super(CNN, self).__init__()
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(2, 2)

        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool2d(2, 2)

        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.relu3 = nn.ReLU()
        self.pool3 = nn.MaxPool2d(2, 2)

        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(128 * 4 * 4, 512)
        self.relu4 = nn.ReLU()
        # self.dropout = nn.Dropout(0.5)
        self.fc2 = nn.Linear(512, 10)

    def forward(self, x):
        x = self.pool1(self.relu1(self.conv1(x)))
        x = self.pool2(self.relu2(self.conv2(x)))
        x = self.pool3(self.relu3(self.conv3(x)))
        x = self.flatten(x)
        x = self.relu4(self.fc1(x))
        # x = self.dropout(x)
        x = self.fc2(x)
        return x


# Flask ilovasini yaratish
app = Flask(__name__)

# Modelni yuklash
model = CNN()  # CNN modelini yaratish
model.load_state_dict(torch.load('cnn_cifar10.pth', map_location=torch.device('cpu')))
model.eval()

# Transformatsiya (rasmni o'zgartirish)
transform = transforms.Compose([
    transforms.Resize((32, 32)),
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])


# Rasmni tahlil qilish
def predict_image(image_path):
    image = Image.open(image_path).convert('RGB')
    image = transform(image).unsqueeze(0)  # Rasmni tensor formatiga o'zgartirish
    with torch.no_grad():
        output = model(image)
        _, predicted = torch.max(output, 1)
    return predicted.item()


@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        if 'file' not in request.files:
            return 'No file part'

        file = request.files['file']
        if file.filename == '':
            return 'No selected file'

        # Faylni saqlash va predict qilish
        filename = file.filename
        image_path = os.path.join('static', filename)  # Rasmni static papkaga saqlaymiz
        file.save(image_path)

        predicted_class = predict_image(image_path)
        class_names = ['airplane', 'automobile', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck']
        prediction = class_names[predicted_class]

        # JSON orqali javob yuborish
        return jsonify({
            'filename': filename,
            'image_path': image_path,
            'prediction': prediction
        })

    return render_template('index.html')


if __name__ == '__main__':
    app.run(debug=True)
