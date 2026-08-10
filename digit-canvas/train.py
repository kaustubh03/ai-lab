import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

torch.manual_seed(0)
device = "mps" if torch.backends.mps.is_available() else "cpu"

# ---- 1. load MNIST ----
transform = transforms.ToTensor()
train_data = datasets.MNIST(root="./data", train=True, download=True, transform=transform)
test_data  = datasets.MNIST(root="./data", train=False, download=True, transform=transform)

train_loader = DataLoader(train_data, batch_size=64, shuffle=True)
test_loader  = DataLoader(test_data, batch_size=1000)

# ---- 2. same 3-layer MLP from the chapter exercise ----
model = nn.Sequential(
    nn.Flatten(),
    nn.Linear(784, 128),
    nn.ReLU(),
    nn.Linear(128, 64),
    nn.ReLU(),
    nn.Linear(64, 10)
).to(device)

opt = torch.optim.Adam(model.parameters(), lr=1e-3)
loss_fn = nn.CrossEntropyLoss()

# ---- 3. train ----
EPOCHS = 5
for epoch in range(EPOCHS):
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
        opt.zero_grad()
        pred = model(images)
        loss = loss_fn(pred, labels)
        loss.backward()
        opt.step()
    print(f"epoch {epoch} done, last batch loss: {loss.item():.4f}")

# ---- 4. quick accuracy check ----
model.eval()
correct, total = 0, 0
with torch.no_grad():
    for images, labels in test_loader:
        images, labels = images.to(device), labels.to(device)
        guesses = model(images).argmax(dim=1)
        correct += (guesses == labels).sum().item()
        total += labels.size(0)
print(f"test accuracy: {correct/total*100:.2f}%")

# ---- 5. NEW: save the trained weights to a file ----
# without this, the web app would have to retrain from scratch every time
# it starts up. this saves just the learned numbers (weights/biases),
# not the training code -- the server will rebuild the same architecture
# and load these numbers into it.
torch.save(model.state_dict(), "mnist_model.pth")
print("saved model to mnist_model.pth")