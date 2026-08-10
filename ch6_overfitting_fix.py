import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets,transforms
import matplotlib.pyplot as plt

torch.manual_seed(0)
device = "mps" if torch.backends.mps.is_available() else "cpu"

transform = transforms.ToTensor()

full_train = datasets.MNIST(root="./data", train=True, download=True, transform=transform)
val_data = datasets.MNIST(root="./data", train=False, download=True, transform=transform)

small_train = Subset(full_train, range(200))

train_loader = DataLoader(small_train, batch_size=200)

val_loader = DataLoader(val_data, batch_size=1000)

model = nn.Sequential(
    nn.Flatten(),
    nn.Linear(784,128),
    nn.ReLU(),
    nn.Linear(128,64),
    nn.ReLU(),
    nn.Linear(64,10)
).to(device);

opt = torch.optim.Adam(model.parameters(), lr=1e-3)
loss_fn = nn.CrossEntropyLoss();
train_losses = []
val_losses = []
EPOCHS = 200

for epoch in range(EPOCHS):
    model.train()
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)

        opt.zero_grad()
        pred = model(images)
        loss = loss_fn(pred, labels)
        loss.backward()
        opt.step()
    train_losses.append(loss.item())

    model.eval()
    with torch.no_grad():
        val_loss_total, n_batches = 0.0, 0
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            pred = model(images)
            val_loss_total += loss_fn(pred, labels).item()
            n_batches += 1
        val_losses.append(val_loss_total /n_batches)
    
    if epoch % 20 == 0:
        print(f"Epoch {epoch+1}/{EPOCHS} completed., last batch loss: {loss.item():.4f}, val loss: {val_losses[-1]:.4f}")
print(f"Final train loss: {train_losses[-1]:.4f}, val loss: {val_losses[-1]:.4f}")

plt.plot(train_losses, label="train loss 200 images")
plt.plot(val_losses, label="val loss 10000 unseen images")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.legend()
plt.title("Overfitting: Train loss vs Val loss")
plt.savefig("ch6_overfitting.png")
plt.show()