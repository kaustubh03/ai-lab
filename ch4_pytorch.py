import torch
import torch.nn as nn
import matplotlib.pyplot as plt

device = "mps" if torch.backends.mps.is_available() else "cpu"

# ---- new hidden rule: a curve, not a line ----
# spread x between -2 and 2 so we see the bend (up, then down, then up again)

trips = torch.rand(100, 1) * 4 - 2

# the hidden true rule we're pretending not to know: fare = trips^3 - trips + noise
# noise = the meter wobble, real data is never perfectly clean

noise = torch.randn(100,1) * 0.1

fares = trips ** 3 - trips + noise

trips = trips.to(device)
fares = fares.to(device)

# ---- 2. Build the station, the knob-turner, and the taste-test ----
# model = nn.Linear(1,1).to(device)
model = nn.Sequential(
    nn.Linear(1, 16),
    nn.ReLU(),
    nn.Linear(16,1)
).to(device)
opt = torch.optim.Adam(model.parameters(), lr=0.1)

loss_fn = nn.MSELoss()

# ---- 3. Train the model ----


for epoch in range(2000):
    #clear the station
    opt.zero_grad()

    #make a prediction
    y_pred = model(trips)
    
    #measure the loss
    loss = loss_fn(y_pred,fares)

    #reverse the loss
    loss.backward()

    opt.step()
    if epoch % 200 == 0:
        print(f"Epoch {epoch} loss: {loss.item():.4f}")

# ---- 4. Check what the model guessed vs the real recipe ----
print("final loss:", loss.item())

# ---- plot: true fares vs the model's predicted fares ----
# matplotlib only understands plain numbers, not PyTorch tensors that are
# still attached to the GPU/MPS device or to the gradient-tracking graph,
# so we detach (drop gradient tracking) -> cpu (bring back from GPU) -> numpy
trips_np = trips.detach().cpu().numpy()
fares_np = fares.detach().cpu().numpy()
y_pred_np = y_pred.detach().cpu().numpy()

order = trips_np[:, 0].argsort()
 
plt.scatter(trips_np, fares_np, alpha=0.5, label="true fares (with noise)")
plt.plot(trips_np[order], y_pred_np[order], color="red", linewidth=2, label="model prediction")
plt.xlabel("trips (x)")
plt.ylabel("fares (y)")
plt.legend()
plt.title("y = x^3 - x : model fit")
plt.savefig("ch4_fit.png")
plt.show()
