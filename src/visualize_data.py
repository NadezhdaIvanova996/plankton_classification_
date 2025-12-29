from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import random

# Трансформации (простые для визуализации)
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.Grayscale(num_output_channels=3),  # для 3 каналов
    transforms.ToTensor()
])

train_dataset = datasets.ImageFolder('data/train', transform=transform)

class_names = train_dataset.classes
print(f"Классы: {class_names}")
print(f"Всего в train: {len(train_dataset)} изображений\n")

# Загрузчик
loader = DataLoader(train_dataset, batch_size=6, shuffle=True)

# Берём один батч
images, labels = next(iter(loader))

plt.figure(figsize=(15, 10))
for i in range(6):
    plt.subplot(2, 3, i+1)
    # Преобразуем тензор в изображение
    img = images[i].permute(1, 2, 0)
    plt.imshow(img, cmap='gray' if img.shape[2] == 1 else None)
    plt.title(f"{class_names[labels[i]]}", fontsize=14)
    plt.axis('off')
plt.suptitle("Примеры изображений из твоего train датасета", fontsize=16)
plt.show()