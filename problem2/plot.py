import json
import matplotlib.pyplot as plt

# Load log
with open("results/training_log.json", "r") as f:
    log = json.load(f)

train = log["train"]
val = log.get("val", [])

epochs = list(range(len(train)))

train_loss = [e["total_loss"] for e in train]
val_loss = [e["total_loss"] for e in val] if val else []
kl_low = [e["kl_low"] for e in train]
kl_high = [e["kl_high"] for e in train]

plt.figure(figsize=(10, 5))

# ---- subplot 1: total & val loss ----
plt.subplot(1, 2, 1)
plt.plot(epochs, train_loss, label="Train total loss")
if val_loss:
    plt.plot(range(len(val_loss)), val_loss, label="Val total loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Training and Validation Loss")
plt.legend()

# ---- subplot 2: KL divergences ----
plt.subplot(1, 2, 2)
plt.plot(epochs, kl_low, label="KL low")
plt.plot(epochs, kl_high, label="KL high")
plt.xlabel("Epoch")
plt.ylabel("KL Divergence")
plt.title("KL Divergences over Training")
plt.legend()

plt.tight_layout()
plt.savefig("results/training_curves.png", dpi=150)
plt.show()
