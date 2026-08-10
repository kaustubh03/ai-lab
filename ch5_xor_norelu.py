import torch
torch.manual_seed(0)
device ="mps" if torch.backends.mps.is_available() else "cpu"

X = torch.tensor([[0.,0],[0.,1.],[1.,0.],[1.,1.]], device=device)
Y = torch.tensor([[0.],[1.],[1.],[0.]], device=device)

W1 = torch.randn(2,8, requires_grad=True, device=device)
b1 = torch.zeros(8, requires_grad=True, device=device)

W2 = torch.randn(8,1, requires_grad=True, device=device)
b2 = torch.zeros(1, requires_grad=True, device=device)

params = [W1,b1, W2,b2]

opt = torch.optim.Adam(params, lr=0.05)

for step in range(2000):
    opt.zero_grad()

    h = X @ W1 + b1
    pred = torch.sigmoid(h @ W2 + b2)
    loss = torch.nn.functional.binary_cross_entropy(pred, Y)
    loss.backward()
    opt.step()

    if step % 400 == 0:
        print(f"Step {step} loss: {loss.item():.4f}")


print("predictions:", pred.round().squeeze())
print("targets:", Y.squeeze())