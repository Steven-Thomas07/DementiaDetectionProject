import torch
import torch.nn as nn
from torch.optim import Adam
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report, f1_score, confusion_matrix, roc_auc_score
from tqdm import tqdm
import numpy as np
import os
from src.dataset import OASISDataset
from src.utils import get_data_loaders
from src.models import ResNet18_4class

# Set device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def train():
    # Class names
    class_names = ['Non Demented', 'Very mild Dementia', 'Mild Dementia', 'Moderate Dementia']

    # Create data loaders
    root_dir = 'data/oasis-mri/Data'
    train_loader, val_loader, test_loader = get_data_loaders(root_dir, batch_size=32)

    # Instantiate model
    model = ResNet18_4class()
    model.to(device)

    # Loss and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = Adam(model.parameters(), lr=1e-4)

    # Early stopping
    best_val_acc = 0.0
    patience = 3
    patience_counter = 0

    num_epochs = 8
    for epoch in range(num_epochs):
        # Training
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0
        for images, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs} (Train)"):
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            train_total += labels.size(0)
            train_correct += (predicted == labels).sum().item()
        train_loss /= len(train_loader)
        train_acc = 100 * train_correct / train_total if train_total > 0 else 0.0

        # Validation
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        val_preds = []
        val_labels = []
        with torch.no_grad():
            for images, labels in tqdm(val_loader, desc=f"Epoch {epoch+1}/{num_epochs} (Val)"):
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                val_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                val_total += labels.size(0)
                val_correct += (predicted == labels).sum().item()
                val_preds.extend(predicted.cpu().numpy())
                val_labels.extend(labels.cpu().numpy())
        val_loss /= len(val_loader)
        val_acc = 100 * val_correct / val_total if val_total > 0 else 0.0

        print(f'Epoch {epoch+1}/{num_epochs}: Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%, Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%')

        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience_counter = 0
            torch.save(model.state_dict(), 'model.pth')
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print("Early stopping")
                break

    # Load best model and evaluate on test
    if os.path.exists('model.pth'):
        model.load_state_dict(torch.load('model.pth'))
    model.eval()
    test_correct = 0
    test_total = 0
    test_preds = []
    test_labels = []
    test_probs = []
    with torch.no_grad():
        for images, labels in tqdm(test_loader, desc="Testing"):
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            probs = torch.nn.functional.softmax(outputs, dim=1)
            _, predicted = torch.max(outputs.data, 1)
            test_total += labels.size(0)
            test_correct += (predicted == labels).sum().item()
            test_preds.extend(predicted.cpu().numpy())
            test_labels.extend(labels.cpu().numpy())
            test_probs.extend(probs.cpu().numpy())
    test_acc = 100 * test_correct / test_total if test_total > 0 else 0.0
    print(f'Final Test Accuracy: {test_acc:.2f}%')

    # Additional test metrics
    test_f1 = f1_score(test_labels, test_preds, average=None)
    # Convert list of probability rows to numpy array with shape (n_samples, n_classes)
    test_probs = np.array(test_probs)
    try:
        test_auc = roc_auc_score(test_labels, test_probs, multi_class='ovr')
    except Exception as e:
        print(f'Could not compute ROC AUC: {e}')
        test_auc = None
    cm = confusion_matrix(test_labels, test_preds)
    print(f'Final Test Accuracy: {test_acc:.2f}%')
    if test_auc is not None:
        print(f'Test AUC: {test_auc:.4f}')
    print('Confusion Matrix:')
    print(cm)
    print('Per-class Precision/Recall/F1:')
    print(classification_report(test_labels, test_preds, target_names=class_names))

    # Per-class F1
    for i, cls in enumerate(class_names):
        if i < len(test_f1):
            print(f'{cls} F1: {test_f1[i]:.4f}')


if __name__ == '__main__':
    train()
