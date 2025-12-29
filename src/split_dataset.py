import os
import shutil
from sklearn.model_selection import train_test_split
import random

# Пути
data_dir = 'data'  #основная папка с классами
train_dir = os.path.join(data_dir, 'train')
val_dir = os.path.join(data_dir, 'val')

# Создаём папки train и val
os.makedirs(train_dir, exist_ok=True)
os.makedirs(val_dir, exist_ok=True)

#классы
classes = ['amoeba', 'Leegaardiella_ovalis', 'Mesodinium_sp']

for cls in classes:
    cls_path = os.path.join(data_dir, cls)
    if not os.path.exists(cls_path):
        print(f"Папка не найдена: {cls_path}")
        continue
    
    train_cls_path = os.path.join(train_dir, cls)
    val_cls_path = os.path.join(val_dir, cls)
    os.makedirs(train_cls_path, exist_ok=True)
    os.makedirs(val_cls_path, exist_ok=True)
    
    # Все изображения в классе
    images = [f for f in os.listdir(cls_path) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    print(f"{cls}: {len(images)} изображений")
    
    if len(images) == 0:
        print(f"Нет изображений в {cls}")
        continue
    
    random.shuffle(images)
    
    # Делаем несбалансированным: для amoeba — 80% train, для остальных — 70% train
    if cls == 'amoeba':
        test_size = 0.20  # 20% в val
    else:
        test_size = 0.30  # 30% в val → меньше в train
    
    train_images, val_images = train_test_split(images, test_size=test_size, random_state=42)
    
    # Копируем в train
    for img in train_images:
        shutil.copy(os.path.join(cls_path, img), os.path.join(train_cls_path, img))
    
    # Копируем в val
    for img in val_images:
        shutil.copy(os.path.join(cls_path, img), os.path.join(val_cls_path, img))
    
    print(f"{cls}: train={len(train_images)}, val={len(val_images)}")

print("Разделение датасета завершено! 🚀")