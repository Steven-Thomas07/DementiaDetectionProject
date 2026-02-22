import time
import math
import sys
import os
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.utils.data import DataLoader

# Ensure project root is on sys.path so `src` can be imported
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.dataset import OASISDataset
from src.models import ResNet18_4class

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
def main():
    batch_size = 32
    num_batches = 10
    root_dir = 'data/oasis-mri/Data'

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('Device:', device)
    if device.type == 'cuda':
        try:
            print('GPU:', torch.cuda.get_device_name(0))
        except Exception:
            pass

    # Dataset and loader (use single-process data loading on Windows)
    dataset = OASISDataset(root_dir, train=True)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=(device.type=='cuda'))

    print('Dataset size:', len(dataset))

    model = ResNet18_4class().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = Adam(model.parameters(), lr=1e-4)

    # Warm-up a few batches
    it = iter(loader)
    for _ in range(3):
        try:
            imgs, labels = next(it)
        except StopIteration:
            break
        imgs, labels = imgs.to(device), labels.to(device)
        _ = model(imgs)

    # Timed batches
    times = []
    count = 0
    it = iter(loader)
    while count < num_batches:
        try:
            imgs, labels = next(it)
        except StopIteration:
            break
        imgs, labels = imgs.to(device), labels.to(device)
        t0 = time.time()
        outputs = model(imgs)
        loss = criterion(outputs, labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        t1 = time.time()
        times.append(t1 - t0)
        count += 1
        print(f'Batch {count} time: {times[-1]:.4f}s')

    if len(times) == 0:
        print('No batches measured (dataset may be empty)')
    else:
        avg = sum(times)/len(times)
        steps_per_epoch = math.ceil(len(dataset)/batch_size)
        epoch_time = avg * steps_per_epoch
        total_time = epoch_time * 10  # for 10 epochs as in train.py
        print(f'Avg batch time: {avg:.4f}s')
        print(f'Estimated time per epoch: {epoch_time/60:.2f} minutes')
        print(f'Estimated time for 10 epochs: {total_time/60:.2f} minutes')


if __name__ == '__main__':
    main()
