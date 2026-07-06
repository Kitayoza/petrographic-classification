"""
Мульти-классификация шлифов по 7 признакам
Без утечки данных - группировка по имени файла
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms, models
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import os
import random
from PIL import Image
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.model_selection import train_test_split
from collections import defaultdict
import warnings
import logging
warnings.filterwarnings('ignore')


class Config:
    DATA_ROOT = r"E:\Шлифы для ИИ"
    
    TABLES = [
        'табл. 1 окатанность обломков',
        'табл.2 сортировка обломков',
        'табл.3 мин состав облом',
        'табл. 4 мин.сост.цемента',
        'табл.5 цемент по кол. и хар-ру распр',
        'табл. 6 цемент по  межзерн. заполнению',
        'табл. 7 цемент по взаимоотн. с обломками'
    ]
    
    IMG_SIZE = 224
    BATCH_SIZE = 32
    EPOCHS = 50
    LEARNING_RATE = 0.0001
    MIN_IMAGES_PER_CLASS = 10
    TARGET_IMAGES_PER_CLASS = 200
    
    TRAIN_RATIO = 0.7
    VAL_RATIO = 0.15
    TEST_RATIO = 0.15
    
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    DROPOUT_FC1 = 0.4
    DROPOUT_FC2 = 0.3
    WEIGHT_DECAY = 0.01


def collect_data_for_table_no_leakage(data_root, table_name):
    """Собирает данные, группируя по имени файла"""
    file_data = defaultdict(lambda: defaultdict(list))
    
    print(f"\nОбработка: {table_name}")
    
    for block_name in os.listdir(data_root):
        block_path = os.path.join(data_root, block_name)
        if not os.path.isdir(block_path):
            continue
        
        table_path = os.path.join(block_path, table_name)
        if not os.path.isdir(table_path):
            continue
        
        for class_name in os.listdir(table_path):
            class_path = os.path.join(table_path, class_name)
            if not os.path.isdir(class_path):
                continue
            
            for root, dirs, files in os.walk(class_path):
                for file in files:
                    if file.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
                        full_path = os.path.join(root, file)
                        filename = file
                        file_data[filename][class_name].append(full_path)
    
    conflicts = {f: classes for f, classes in file_data.items() if len(classes) > 1}
    
    if conflicts:
        print(f"\nВНИМАНИЕ: Найдено {len(conflicts)} конфликтных файлов!")
        
        class_sizes = defaultdict(int)
        for filename, classes in file_data.items():
            for class_name in classes.keys():
                all_paths = set()
                for f, cls_dict in file_data.items():
                    if class_name in cls_dict:
                        all_paths.update(cls_dict[class_name])
                class_sizes[class_name] = len(all_paths)
        
        for filename, classes in list(conflicts.items())[:5]:
            class_list = list(classes.keys())
            smallest_class = min(class_list, key=lambda x: class_sizes.get(x, float('inf')))
            print(f"  {filename}: назначен к '{smallest_class}'")
    
    images_by_class = defaultdict(list)
    
    for filename, classes in file_data.items():
        class_list = list(classes.keys())
        
        if len(class_list) == 1:
            primary_class = class_list[0]
        else:
            primary_class = min(class_list, key=lambda x: class_sizes.get(x, float('inf')))
        
        first_path = list(classes[primary_class])[0]
        images_by_class[primary_class].append(first_path)
    
    filtered_images_by_class = defaultdict(list)
    excluded_classes = []
    
    for class_name, images in images_by_class.items():
        if len(images) >= Config.MIN_IMAGES_PER_CLASS:
            filtered_images_by_class[class_name] = images
        else:
            excluded_classes.append((class_name, len(images)))
    
    if excluded_classes:
        print(f"\nИсключено {len(excluded_classes)} классов с малым количеством изображений")
    
    print(f"Найдено классов (после фильтрации): {len(filtered_images_by_class)}")
    for class_name, images in sorted(filtered_images_by_class.items()):
        count = len(images)
        bar = '█' * min(int(count / 10), 50)
        print(f"  {class_name[:35]:35} {count:4d} {bar}")
    
    total_images = sum(len(imgs) for imgs in filtered_images_by_class.values())
    print(f"Всего уникальных изображений: {total_images}")
    
    return filtered_images_by_class


class BalancedDataset(Dataset):
    def __init__(self, images_by_class, class_to_idx, transform=None, target_count=None, is_training=True):
        self.class_to_idx = class_to_idx
        self.transform = transform
        self.is_training = is_training
        self.samples = []
        
        total_original = 0
        total_final = 0
        
        print(f"\nФормирование выборки ({'TRAIN' if is_training else 'VAL/TEST'}):")
        
        for class_name, images in images_by_class.items():
            label = class_to_idx[class_name]
            original_count = len(images)
            total_original += original_count
            
            if is_training and target_count is not None and original_count < target_count:
                augmented_images = images.copy()
                while len(augmented_images) < target_count:
                    augmented_images.append(random.choice(images))
                
                final_images = augmented_images
                final_count = len(final_images)
                total_final += final_count
                
                print(f"  {class_name:<35} {original_count:4d} -> {final_count:4d} (дополнено)")
            else:
                final_images = images
                final_count = len(final_images)
                total_final += final_count
                
                if is_training:
                    print(f"  {class_name:<35} {original_count:4d} -> {final_count:4d}")
                else:
                    print(f"  {class_name:<35} {final_count:4d}")
            
            for img_path in final_images:
                self.samples.append((img_path, label))
        
        if is_training and total_original != total_final:
            print(f"ИТОГО в TRAIN: {total_original} реальных -> {total_final} с аугментацией")
        else:
            print(f"ИТОГО: {total_final} изображений")
            
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        try:
            image = Image.open(img_path).convert('RGB')
        except Exception as e:
            print(f"Ошибка загрузки {img_path}: {e}")
            image = Image.new('RGB', (Config.IMG_SIZE, Config.IMG_SIZE), color='black')
        
        if self.transform:
            image = self.transform(image)
        
        return image, label


def get_transforms(is_training=True):
    if is_training:
        return transforms.Compose([
            transforms.Resize((Config.IMG_SIZE, Config.IMG_SIZE)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.3),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    else:
        return transforms.Compose([
            transforms.Resize((Config.IMG_SIZE, Config.IMG_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])


def create_model(num_classes):
    model = models.resnet34(weights=models.ResNet34_Weights.IMAGENET1K_V1)
    
    for param in model.parameters():
        param.requires_grad = False
    
    for param in model.layer4.parameters():
        param.requires_grad = True
    for param in model.layer3.parameters():
        param.requires_grad = True
    
    num_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Linear(num_features, 256),
        nn.BatchNorm1d(256),
        nn.ReLU(),
        nn.Dropout(Config.DROPOUT_FC1),
        nn.Linear(256, 128),
        nn.BatchNorm1d(128),
        nn.ReLU(),
        nn.Dropout(Config.DROPOUT_FC2),
        nn.Linear(128, num_classes)
    )
    
    return model.to(Config.DEVICE)


def evaluate_model(model, loader, class_names, device, phase_name="Test"):
    model.eval()
    all_preds = []
    all_labels = []
    correct = 0
    total = 0
    
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    
    accuracy = 100.0 * correct / total
    
    print(f"\n{phase_name} Results:")
    print(f"Accuracy: {accuracy:.2f}% ({correct}/{total})")
    
    if len(class_names) > 1:
        report = classification_report(all_labels, all_preds, target_names=class_names, output_dict=True, zero_division=0)
        print("\nClassification Report:")
        for class_name in class_names:
            if class_name in report:
                precision = report[class_name]['precision']
                recall = report[class_name]['recall']
                f1 = report[class_name]['f1-score']
                support = report[class_name]['support']
                print(f"  {class_name[:30]:30} P: {precision:.3f} R: {recall:.3f} F1: {f1:.3f} ({support})")
    
    cm = confusion_matrix(all_labels, all_preds)
    return accuracy, cm, all_preds, all_labels


def plot_confusion_matrix(cm, class_names, table_name, phase_name="Test"):
    plt.figure(figsize=(10, 8))
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    
    sns.heatmap(cm_normalized, annot=True, fmt='.2f', xticklabels=class_names, 
                yticklabels=class_names, cmap='Blues', cbar=True)
    
    plt.title(f'{table_name[:40]}\n{phase_name} Confusion Matrix (Normalized)', fontsize=12)
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    
    safe_name = table_name.replace(' ', '_').replace('.', '').replace('№', 'N')
    plt.savefig(f'{safe_name}_{phase_name.lower()}_confusion_matrix.png', dpi=150)
    plt.close()
    print(f"Матрица ошибок сохранена: {safe_name}_{phase_name.lower()}_confusion_matrix.png")


def train_model(model, train_loader, val_loader, test_loader, class_names, table_name, num_classes):
    original_counts = defaultdict(int)
    for _, label in train_loader.dataset.samples:
        original_counts[label] += 1
        
    print(f"\nРаспределение классов в тренировочном наборе:")
    for idx, count in sorted(original_counts.items()):
        class_name = class_names[idx]
        print(f"  {class_name}: {count} изображений")
    
    class_weights = torch.zeros(num_classes, device=Config.DEVICE)
    for idx, count in original_counts.items():
        class_weights[idx] = len(original_counts) / (num_classes * count)
    
    print(f"\nВеса классов для CrossEntropyLoss:")
    for idx, weight in enumerate(class_weights):
        print(f"  {class_names[idx]}: {weight:.3f}")
    
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = optim.AdamW(model.parameters(), lr=Config.LEARNING_RATE, weight_decay=Config.WEIGHT_DECAY)
    
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=0.5, patience=4
    )
    
    best_val_acc = 0.0
    best_model_state = None
    best_epoch = 0
    patience_counter = 0
    patience = 12
    
    train_losses, val_losses = [], []
    train_accs, val_accs = [], []
    
    safe_name = table_name.replace(' ', '_').replace('.', '').replace('№', 'N')
    log_file = f'{safe_name}_training.log'
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file, encoding='utf-8', mode='w'),
            logging.StreamHandler()
        ],
        force=True
    )
    
    logger = logging.getLogger(__name__)
    logger.info(f"Начало обучения: {table_name}")
    logger.info(f"Классов: {num_classes}, Epochs: {Config.EPOCHS}, LR: {Config.LEARNING_RATE}")
    
    print(f"\n{'='*80}")
    print(f"Обучение: {table_name} (классов: {num_classes})")
    print(f"{'='*80}")
    
    for epoch in range(Config.EPOCHS):
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0
        
        for images, labels in train_loader:
            images, labels = images.to(Config.DEVICE), labels.to(Config.DEVICE)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            train_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            train_total += labels.size(0)
            train_correct += (predicted == labels).sum().item()
        
        train_acc = 100.0 * train_correct / train_total
        train_loss_avg = train_loss / len(train_loader)
        
        model.eval()
        val_correct = 0
        val_total = 0
        val_loss = 0.0
        
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(Config.DEVICE), labels.to(Config.DEVICE)
                outputs = model(images)
                loss = criterion(outputs, labels)
                val_loss += loss.item()
                _, predicted = torch.max(outputs, 1)
                val_total += labels.size(0)
                val_correct += (predicted == labels).sum().item()
        
        val_acc = 100.0 * val_correct / val_total
        val_loss_avg = val_loss / len(val_loader)
        
        scheduler.step(val_acc)
        
        train_losses.append(train_loss_avg)
        train_accs.append(train_acc)
        val_losses.append(val_loss_avg)
        val_accs.append(val_acc)
        
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_model_state = model.state_dict().copy()
            best_epoch = epoch + 1
            patience_counter = 0
            
            print(f'\nЭпоха [{epoch+1}/{Config.EPOCHS}] NEW BEST Val: {val_acc:.2f}%')
            print(f'Train Loss: {train_loss_avg:.4f} | Acc: {train_acc:.2f}%')
            print(f'Val Loss: {val_loss_avg:.4f} | Acc: {val_acc:.2f}%')
            print(f'Сохранена модель (эпоха {epoch+1})')
            
            logger.info(f"Epoch {epoch+1}: NEW BEST - Val Acc: {val_acc:.2f}% (Model saved)")
        else:
            patience_counter += 1
            
            print(f'\nЭпоха [{epoch+1}/{Config.EPOCHS}] Val: {val_acc:.2f}%')
            print(f'Train Loss: {train_loss_avg:.4f} | Acc: {train_acc:.2f}%')
            print(f'Val Loss: {val_loss_avg:.4f} | Acc: {val_acc:.2f}%')
            print(f'Best Val: {best_val_acc:.2f}% (эпоха {best_epoch}), Patience: {patience_counter}/{patience}')
            
            logger.info(f"Epoch {epoch+1}: Val Acc: {val_acc:.2f}%, Patience: {patience_counter}/{patience}")
        
        if patience_counter >= patience:
            print(f"\nРанняя остановка на эпохе {epoch+1}")
            print(f"Лучшая модель: эпоха {best_epoch} с Val Acc: {best_val_acc:.2f}%")
            logger.info(f"Early stopping at epoch {epoch+1}. Best model: epoch {best_epoch}")
            break
    
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
        print(f"\nЗагружена лучшая модель с эпохи {best_epoch} (Val Acc: {best_val_acc:.2f}%)")
    
    print(f"\n{'='*80}")
    print("ФИНАЛЬНАЯ ОЦЕНКА НА ТЕСТОВОЙ ВЫБОРКЕ")
    print(f"{'='*80}")
    
    final_test_acc, final_cm, final_preds, final_labels = evaluate_model(
        model, test_loader, class_names, Config.DEVICE, "FINAL TEST"
    )
    
    plot_confusion_matrix(final_cm, class_names, table_name, "Final_Test")
    
    final_report = classification_report(final_labels, final_preds, 
                                         target_names=class_names, 
                                         output_dict=True, 
                                         zero_division=0)
    
    plt.figure(figsize=(14, 5))
    
    plt.subplot(1, 2, 1)
    plt.plot(train_accs, label='Train', linewidth=2)
    plt.plot(val_accs, label='Validation', linewidth=2)
    plt.axhline(y=best_val_acc, color='g', linestyle='--', 
                label=f'Best Val: {best_val_acc:.1f}% (epoch {best_epoch})')
    plt.axhline(y=final_test_acc, color='r', linestyle=':', 
                label=f'Final Test: {final_test_acc:.1f}%')
    plt.title(f'{table_name[:30]} - Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy (%)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.subplot(1, 2, 2)
    plt.plot(train_losses, label='Train', linewidth=2)
    plt.plot(val_losses, label='Validation', linewidth=2)
    plt.title(f'{table_name[:30]} - Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'{safe_name}_no_leakage.png', dpi=150)
    plt.close()
    
    logging.shutdown()
    
    return best_model_state, best_val_acc, final_test_acc, final_report


def main():
    results = {}
    
    for table_name in Config.TABLES:
        print(f"\n{'='*80}")
        print(f"ТАБЛИЦА: {table_name}")
        print(f"{'='*80}")
        
        images_by_class = collect_data_for_table_no_leakage(Config.DATA_ROOT, table_name)
        
        if not images_by_class:
            print(f"Нет данных, пропускаем...")
            continue
        
        class_names = sorted(images_by_class.keys())
        class_to_idx = {cls: idx for idx, cls in enumerate(class_names)}
        
        all_files = []
        all_labels = []
        
        for class_name, images in images_by_class.items():
            label = class_to_idx[class_name]
            for img_path in images:
                all_files.append(img_path)
                all_labels.append(label)
        
        X_temp, X_test, y_temp, y_test = train_test_split(
            all_files, all_labels,
            test_size=Config.TEST_RATIO,
            stratify=all_labels,
            random_state=42
        )
        
        val_relative_size = Config.VAL_RATIO / (1 - Config.TEST_RATIO)
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp,
            test_size=val_relative_size,
            stratify=y_temp,
            random_state=42
        )
        
        train_images_by_class = defaultdict(list)
        val_images_by_class = defaultdict(list)
        test_images_by_class = defaultdict(list)
        
        for img_path, label in zip(X_train, y_train):
            class_name = class_names[label]
            train_images_by_class[class_name].append(img_path)
        
        for img_path, label in zip(X_val, y_val):
            class_name = class_names[label]
            val_images_by_class[class_name].append(img_path)
        
        for img_path, label in zip(X_test, y_test):
            class_name = class_names[label]
            test_images_by_class[class_name].append(img_path)
        
        print(f"\nРазделение данных:")
        print(f"Train: {len(X_train)} изображений")
        print(f"Val: {len(X_val)} изображений")
        print(f"Test: {len(X_test)} изображений")
        
        print(f"\nСоздание датасетов...")
        
        train_dataset = BalancedDataset(
            train_images_by_class, class_to_idx,
            transform=get_transforms(is_training=True),
            target_count=Config.TARGET_IMAGES_PER_CLASS,
            is_training=True
        )
        
        val_dataset = BalancedDataset(
            val_images_by_class, class_to_idx,
            transform=get_transforms(is_training=False),
            target_count=None,
            is_training=False
        )
        
        test_dataset = BalancedDataset(
            test_images_by_class, class_to_idx,
            transform=get_transforms(is_training=False),
            target_count=None,
            is_training=False
        )
        
        train_loader = DataLoader(train_dataset, batch_size=Config.BATCH_SIZE, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=Config.BATCH_SIZE, shuffle=False)
        test_loader = DataLoader(test_dataset, batch_size=Config.BATCH_SIZE, shuffle=False)
        
        model = create_model(len(class_names))
        best_model, best_val_acc, final_test_acc, final_report = train_model(
            model, train_loader, val_loader, test_loader,
            class_names, table_name, len(class_names)
        )
        
        safe_name = table_name.replace(' ', '_').replace('.', '').replace('№', 'N')
        torch.save(best_model, f"model_{safe_name}_no_leakage.pth")
        
        results[table_name] = {
            'best_val_accuracy': best_val_acc,
            'final_test_accuracy': final_test_acc,
            'num_classes': len(class_names),
            'train_size': len(X_train),
            'val_size': len(X_val),
            'test_size': len(X_test),
            'class_report': final_report
        }
        
        print(f"\n{table_name}:")
        print(f"Best Val Accuracy: {best_val_acc:.2f}%")
        print(f"Final Test Accuracy: {final_test_acc:.2f}%")
    
    print("\n" + "="*80)
    print("ИТОГОВЫЙ ОТЧЕТ")
    print("="*80)
    print(f"\n{'Таблица':<45} {'Классов':<10} {'Val Acc':<12} {'Test Acc':<12}")
    print("-"*80)
    
    for table_name, res in results.items():
        print(f"{table_name[:42]:<45} {res['num_classes']:<10} {res['best_val_accuracy']:.2f}%{'':6} {res['final_test_accuracy']:.2f}%")
    
    with open('training_report_no_leakage.txt', 'w', encoding='utf-8') as f:
        f.write("="*80 + "\n")
        f.write("ОТЧЕТ ОБУЧЕНИЯ\n")
        f.write("="*80 + "\n\n")
        
        for table_name, res in results.items():
            f.write(f"\n{table_name}\n")
            f.write(f"Best Val Accuracy: {res['best_val_accuracy']:.2f}%\n")
            f.write(f"Final Test Accuracy: {res['final_test_accuracy']:.2f}%\n")
            f.write(f"Train: {res['train_size']}, Val: {res['val_size']}, Test: {res['test_size']}\n")
            
            if 'class_report' in res:
                f.write(f"\nMetrics per class:\n")
                for class_name, metrics in res['class_report'].items():
                    if isinstance(metrics, dict) and 'precision' in metrics:
                        f.write(f"  {class_name}: P={metrics['precision']:.3f}, R={metrics['recall']:.3f}, F1={metrics['f1-score']:.3f}\n")
    
    print("\nОтчет сохранен в training_report_no_leakage.txt")


if __name__ == "__main__":
    main()