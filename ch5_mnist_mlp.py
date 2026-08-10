import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

torch.manual_seed(0)
device = "mps" if torch.backends.mps.is_available() else "cpu"


transform = transforms.ToTensor()
train_data = datasets.MNIST(root="./data", train=True, download=True, transform=transform)
test_data = datasets.MNIST(root="./data", train=False, download=True, transform=transform)
train_loader = DataLoader(train_data, batch_size=64, shuffle=True)
test_loader = DataLoader(test_data, batch_size=1000)


model = nn.Sequential(
    nn.Flatten(),
    nn.Linear(784,128),
    nn.ReLU(),
    nn.Linear(128,64),
    nn.ReLU(),
    nn.Linear(64,10)
).to(device)

opt = torch.optim.Adam(model.parameters(), lr=1e-3)
loss_fn = nn.CrossEntropyLoss()

EPOCHS = 5

for epoch in range(EPOCHS):
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)

        opt.zero_grad()
        pred = model(images)
        loss = loss_fn(pred, labels)
        loss.backward()
        opt.step()
    print(f"Epoch {epoch+1}/{EPOCHS} completed., last batch loss: {loss.item():.4f}")

model.eval()
correct,total = 0,0
allpreds, alllabels = [], []
with torch.no_grad():
    for images, labels in test_loader:
        images, labels = images.to(device), labels.to(device)
        guesses = model(images).argmax(dim=1)
        correct += (guesses == labels).sum().item()
        total += labels.size(0)
        allpreds.append(guesses.cpu())
        alllabels.append(labels.cpu())
print(f"Test accuracy: {correct/total*100:.2f}%")

allpreds = torch.cat(allpreds)
alllabels = torch.cat(alllabels)
confusion = torch.zeros(10, 10, dtype=torch.int64)

for true_digit, guess in zip(alllabels, allpreds):
    confusion[true_digit, guess] += 1
print("Confusion matrix:")
print(confusion)

mistakes = confusion.clone()
mistakes.fill_diagonal_(0)
worst = mistakes.argmax()
true_digit, guess = (worst//10).item(), (worst%10).item()
print(f"Worst confusion: true digit {true_digit} guessed as {guess}, count: {mistakes[true_digit, guess].item()}")