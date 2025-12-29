import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, models
import albumentations as A
from albumentations.pytorch import ToTensorV2
from sklearn.metrics import accuracy_score, f1_score
import numpy as np
import os
from tqdm import tqdm  

# --------------------- Аугментации ---------------------
def get_train_transforms():
    return A.Compose([
        A.Resize(224, 224),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.Rotate(limit=180, p=0.7),
        A.RandomBrightnessContrast(brightness_limit=0.4, contrast_limit=0.4, p=0.7),
        A.GaussNoise(var_limit=(10.0, 80.0), p=0.4),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2()
    ])

def get_val_transforms():
    return A.Compose([
        A.Resize(224, 224),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2()
    ])

# --------------------- Кастомный Dataset для albumentations ---------------------
class AlbumentationDataset(datasets.ImageFolder):
    def __init__(self, root, transform=None):
        super().__init__(root)
        self.transform = transform

    def __getitem__(self, index):
        path, target = self.samples[index]
        image = self.loader(path)
        image = np.array(image)
        if self.transform is not None:
            augmented = self.transform(image=image)
            image = augmented['image']
        return image, target

# --------------------- Основная функция обучения ---------------------
def train_model(strategy="partial", batch_size=16, epochs=10):
    device = torch.device("cpu")
    print(f"\n{'='*60}")
    print(f"ЗАПУСК ЭКСПЕРИМЕНТА")
    print(f"Стратегия: {strategy}")
    print(f"Batch size: {batch_size} | Epochs: {epochs}")
    print(f"Устройство: {device}")
    print(f"{'='*60}\n")

    # Датасеты
    train_dataset = AlbumentationDataset('data/train', transform=get_train_transforms())
    val_dataset = AlbumentationDataset('data/val', transform=get_val_transforms())

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=False)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=False)

    class_names = train_dataset.classes
    print(f"Классы: {class_names}")
    print(f"Train: {len(train_dataset)} изображений | Val: {len(val_dataset)} изображений")

    # Class weights для борьбы с дисбалансом
    class_counts = []
    for cls in class_names:
        count = len(os.listdir(os.path.join('data/train', cls)))
        class_counts.append(count)
    class_counts = np.array(class_counts)
    print(f"Количество в train: {dict(zip(class_names, class_counts))}")

    # Избегаем деления на ноль
    class_weights = np.where(class_counts == 0, 0, 1.0 / class_counts)
    class_weights = class_weights / class_weights.sum() * len(class_names)
    class_weights = torch.tensor(class_weights, dtype=torch.float).to(device)

    # Модель ResNet50
    model = models.resnet50(pretrained=True)
    model.fc = nn.Linear(model.fc.in_features, len(class_names))
    model = model.to(device)

    # Стратегии fine-tuning
    if strategy == "head_only":
        for param in model.parameters():
            param.requires_grad = False
        for param in model.fc.parameters():
            param.requires_grad = True
        print("Заморожен весь backbone, обучается только head")
    elif strategy == "partial":
        for param in model.parameters():
            param.requires_grad = False
        for param in model.layer4.parameters():
            param.requires_grad = True
        for param in model.fc.parameters():
            param.requires_grad = True
        print("Разморожен layer4 + head")
    else:  # full
        print("Обучается вся сеть")

    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=1e-3)

    best_macro_f1 = 0.0

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0

        # Прогресс-бар по батчам
        progress_bar = tqdm(enumerate(train_loader), total=len(train_loader), desc=f"Epoch {epoch+1}/{epochs}")
        for i, (images, labels) in progress_bar:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            progress_bar.set_postfix({'loss': f'{loss.item():.4f}'})

        # Валидация
        model.eval()
        all_preds = []
        all_labels = []
        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(device)
                outputs = model(images)
                preds = torch.argmax(outputs, dim=1)
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.numpy())

        acc = accuracy_score(all_labels, all_preds)
        macro_f1 = f1_score(all_labels, all_preds, average='macro', zero_division=0)

        print(f"\n>>> Эпоха {epoch+1}/{epochs} завершена")
        print(f"    Val Accuracy: {acc:.4f}")
        print(f"    Val Macro F1: {macro_f1:.4f}\n")

        if macro_f1 > best_macro_f1:
            best_macro_f1 = macro_f1
            torch.save(model.state_dict(), f"best_model_{strategy}_bs{batch_size}.pth")
            print(f"    💾 Сохранена лучшая модель (Macro F1 = {macro_f1:.4f})")

    print(f"\nЭксперимент {strategy} завершён!")
    print(f"Лучший Macro F1: {best_macro_f1:.4f}\n")

# --------------------- Запуск экспериментов ---------------------
if __name__ == "__main__":
    # Для быстрого теста — один эксперимент
    train_model(strategy="partial", batch_size=16, epochs=10)

  
    # train_model(strategy="head_only", batch_size=16, epochs=10)
    # train_model(strategy="full", batch_size=8, epochs=10)