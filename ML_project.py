# CNN + LSTM for Video Action Recognition on HMDB51


# A)Install & imports

import os
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import kagglehub
from PIL import Image

# B)Config
class Config:
    # Dataset
    NUM_CLASSES     = 10        
    NUM_FRAMES      = 20        
    IMG_SIZE        = 224
    SEED            = 42

    # Training
    BATCH_SIZE      = 8
    EPOCHS          = 15
    LR              = 1e-4
    WEIGHT_DECAY    = 1e-5

    # Model
    FEATURE_DIM     = 2048      
    LSTM_HIDDEN     = 256
    LSTM_LAYERS     = 2
    DROPOUT         = 0.5

    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

cfg = Config()
torch.manual_seed(cfg.SEED)
random.seed(cfg.SEED)
np.random.seed(cfg.SEED)
print(f"Using device: {cfg.DEVICE}")


# C)Download Dataset
path = kagglehub.dataset_download("easonlll/hmdb51")
print("Dataset root:", path)

dataset_root = path
for entry in os.listdir(path):
    candidate = os.path.join(path, entry)
    if os.path.isdir(candidate) and not entry.startswith("."):
        inner = os.listdir(candidate)
        if any(os.path.isdir(os.path.join(candidate, x)) for x in inner):
            dataset_root = candidate
            break

print("Using dataset root:", dataset_root)
all_classes = sorted([
    d for d in os.listdir(dataset_root)
    if os.path.isdir(os.path.join(dataset_root, d))
])
print(f"Found {len(all_classes)} action classes total")


# C) Dataset class
class HMDB51FrameDataset(Dataset):
    """
    Reads pre-extracted frames from the nested structure:
        <root>/<action_class>/<clip_name>/<frame_*.jpg>

    Returns a tensor of shape (num_frames, 3, 224, 224) per clip.
    """

    def __init__(self, samples, class_to_idx, num_frames=20, transform=None,
                 drop_first_k=0):
        """
        samples      : list of (clip_dir_path, class_name) tuples
        class_to_idx : dict mapping class name → integer index
        drop_first_k : drop first k frames (used in the ablation experiment)
        """
        self.samples      = samples
        self.class_to_idx = class_to_idx
        self.num_frames   = num_frames
        self.transform    = transform
        self.drop_first_k = drop_first_k

    def _load_frames(self, clip_dir):
        """Load and uniformly sample num_frames frames from a clip directory."""
        exts = (".jpg", ".jpeg", ".png")
        all_files = sorted([
            f for f in os.listdir(clip_dir)
            if f.lower().endswith(exts)
        ])

        if self.drop_first_k > 0:
            all_files = all_files[self.drop_first_k:]

        if len(all_files) == 0:
            return [Image.new("RGB", (cfg.IMG_SIZE, cfg.IMG_SIZE))] * self.num_frames

        # uniform temporal sampling
        indices = np.linspace(0, len(all_files) - 1, self.num_frames, dtype=int)
        frames  = []
        for idx in indices:
            img_path = os.path.join(clip_dir, all_files[idx])
            img = Image.open(img_path).convert("RGB")
            frames.append(img)
        return frames

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        clip_dir, class_name = self.samples[idx]
        label  = self.class_to_idx[class_name]
        frames = self._load_frames(clip_dir)

        if self.transform:
            frames = [self.transform(f) for f in frames]

        clip_tensor = torch.stack(frames, dim=0)
        return clip_tensor, label


def build_sample_list(dataset_root, selected_classes):
    """
    Walk root/<class>/<clip_dir>/ and collect (clip_dir_path, class_name).
    """
    samples = []
    for class_name in selected_classes:
        class_dir = os.path.join(dataset_root, class_name)
        for clip_name in os.listdir(class_dir):
            clip_dir = os.path.join(class_dir, clip_name)
            if os.path.isdir(clip_dir):
                samples.append((clip_dir, class_name))
    return samples


# D) Select classes & build splits
selected_classes = all_classes[:cfg.NUM_CLASSES]
class_to_idx     = {c: i for i, c in enumerate(selected_classes)}
idx_to_class     = {i: c for c, i in class_to_idx.items()}

print(f"\nSelected {cfg.NUM_CLASSES} classes: {selected_classes}")

all_samples = build_sample_list(dataset_root, selected_classes)
print(f"Total clips found: {len(all_samples)}")

labels = [class_to_idx[s[1]] for s in all_samples]
train_samples, val_samples = train_test_split(
    all_samples, test_size=0.2, random_state=cfg.SEED, stratify=labels
)
print(f"Train clips: {len(train_samples)} | Val clips: {len(val_samples)}")


# e)Transforms
train_transform = transforms.Compose([
    transforms.Resize((cfg.IMG_SIZE, cfg.IMG_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

val_transform = transforms.Compose([
    transforms.Resize((cfg.IMG_SIZE, cfg.IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])


def make_loaders(num_frames, drop_first_k=0):
    """Build DataLoaders for a given num_frames (used in experiments)."""
    train_ds = HMDB51FrameDataset(train_samples, class_to_idx,
                                   num_frames=num_frames,
                                   transform=train_transform,
                                   drop_first_k=drop_first_k)
    val_ds   = HMDB51FrameDataset(val_samples, class_to_idx,
                                   num_frames=num_frames,
                                   transform=val_transform,
                                   drop_first_k=drop_first_k)
    train_loader = DataLoader(train_ds, batch_size=cfg.BATCH_SIZE,
                               shuffle=True,  num_workers=2, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=cfg.BATCH_SIZE,
                               shuffle=False, num_workers=2, pin_memory=True)
    return train_loader, val_loader


# F) Model 
class CNNEncoder(nn.Module):
    """Frozen ResNet50 backbone – returns 2048-d frame embeddings."""
    def __init__(self):
        super().__init__()
        resnet   = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
        # remove final FC layer
        self.backbone = nn.Sequential(*list(resnet.children())[:-1])
        for param in self.backbone.parameters():
            param.requires_grad = False   

    def forward(self, x):
        B, T, C, H, W = x.shape
        x = x.view(B * T, C, H, W)          
        feat = self.backbone(x)           
        feat = feat.view(B, T, -1)         
        return feat


class CNNLSTM(nn.Module):
    """Full CNN + LSTM classifier."""
    def __init__(self, num_classes=cfg.NUM_CLASSES,
                 feature_dim=cfg.FEATURE_DIM,
                 lstm_hidden=cfg.LSTM_HIDDEN,
                 lstm_layers=cfg.LSTM_LAYERS,
                 dropout=cfg.DROPOUT):
        super().__init__()
        self.encoder = CNNEncoder()
        self.lstm    = nn.LSTM(
            input_size  = feature_dim,
            hidden_size = lstm_hidden,
            num_layers  = lstm_layers,
            batch_first = True,
            dropout     = dropout if lstm_layers > 1 else 0.0,
        )
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(lstm_hidden, 128),
            nn.ReLU(),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        feat       = self.encoder(x)          # (B, T, 2048)
        out, _     = self.lstm(feat)          # (B, T, hidden)
        last_step  = out[:, -1, :]            # use last time-step
        logits     = self.classifier(last_step)
        return logits


class CNNOnly(nn.Module):
    """Baseline: average-pool frame features, no temporal model."""
    def __init__(self, num_classes=cfg.NUM_CLASSES,
                 feature_dim=cfg.FEATURE_DIM,
                 dropout=cfg.DROPOUT):
        super().__init__()
        self.encoder    = CNNEncoder()
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(feature_dim, 256),
            nn.ReLU(),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        feat = self.encoder(x)      # (B, T, 2048)
        pooled = feat.mean(dim=1)   # average over frames
        return self.classifier(pooled)


# G) Training functions
def train_one_epoch(model, loader, optimizer, criterion):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for clips, labels in tqdm(loader, leave=False, desc="  train"):
        clips, labels = clips.to(cfg.DEVICE), labels.to(cfg.DEVICE)
        optimizer.zero_grad()
        logits = model(clips)
        loss   = criterion(logits, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * clips.size(0)
        correct    += (logits.argmax(1) == labels).sum().item()
        total      += clips.size(0)
    return total_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, criterion):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    all_preds, all_labels = [], []
    for clips, labels in tqdm(loader, leave=False, desc="  val  "):
        clips, labels = clips.to(cfg.DEVICE), labels.to(cfg.DEVICE)
        logits = model(clips)
        loss   = criterion(logits, labels)
        total_loss += loss.item() * clips.size(0)
        preds = logits.argmax(1)
        correct    += (preds == labels).sum().item()
        total      += clips.size(0)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
    return total_loss / total, correct / total, all_preds, all_labels


def run_experiment(model_class, train_loader, val_loader,
                   label="", epochs=cfg.EPOCHS):
    """Train a model and return history dict + final predictions."""
    model     = model_class().to(cfg.DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=cfg.LR, weight_decay=cfg.WEIGHT_DECAY
    )
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)

    history = {"train_loss": [], "val_loss": [],
               "train_acc":  [], "val_acc":  []}
    best_val_acc = 0.0
    best_state   = None

    print(f"\n{'='*60}")
    print(f"  Experiment: {label}")
    print(f"{'='*60}")

    for epoch in range(1, epochs + 1):
        tr_loss, tr_acc = train_one_epoch(model, train_loader, optimizer, criterion)
        va_loss, va_acc, preds, labels_true = evaluate(model, val_loader, criterion)
        scheduler.step()

        history["train_loss"].append(tr_loss)
        history["val_loss"].append(va_loss)
        history["train_acc"].append(tr_acc)
        history["val_acc"].append(va_acc)

        if va_acc > best_val_acc:
            best_val_acc = va_acc
            best_state   = {k: v.clone() for k, v in model.state_dict().items()}

        print(f"  Epoch {epoch:02d}/{epochs}  "
              f"train_loss={tr_loss:.4f}  train_acc={tr_acc:.3f}  "
              f"val_loss={va_loss:.4f}  val_acc={va_acc:.3f}")


    model.load_state_dict(best_state)
    _, final_acc, final_preds, final_labels = evaluate(model, val_loader, criterion)
    print(f"\n  Best val accuracy: {best_val_acc:.4f}")
    return history, final_preds, final_labels, model


# H) Run main experiment (CNN+LSTM, 20 frames) 
train_loader_20, val_loader_20 = make_loaders(num_frames=20)

history_lstm, preds_lstm, labels_true, best_model = run_experiment(
    CNNLSTM, train_loader_20, val_loader_20, label="CNN + LSTM  (20 frames)"
)

# I) CNN only baseline
history_cnn, preds_cnn, _, _ = run_experiment(
    CNNOnly, train_loader_20, val_loader_20, label="CNN only  (no LSTM)"
)


# J)Ablation A: sequence length 
seq_results = {}
for n_frames in [5, 10, 20]:
    tr_loader, va_loader = make_loaders(num_frames=n_frames)
    hist, _, _, _ = run_experiment(
        CNNLSTM, tr_loader, va_loader,
        label=f"CNN+LSTM  ({n_frames} frames)", epochs=10
    )
    seq_results[n_frames] = max(hist["val_acc"])

print("\nSequence length ablation:")
for k, v in seq_results.items():
    print(f"  {k} frames → val_acc = {v:.4f}")


# k) Ablation B: drop early frames 
drop_results = {}
for drop_k in [0, 3, 6]:
    tr_loader, va_loader = make_loaders(num_frames=20, drop_first_k=drop_k)
    hist, _, _, _ = run_experiment(
        CNNLSTM, tr_loader, va_loader,
        label=f"CNN+LSTM  (drop first {drop_k} frames)", epochs=10
    )
    drop_results[drop_k] = max(hist["val_acc"])

print("\nEarly-frame ablation:")
for k, v in drop_results.items():
    print(f"  Drop first {k} → val_acc = {v:.4f}")


#Plots 
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# Plot 1: Learning curves – LSTM vs CNN-only
ax = axes[0]
ax.plot(history_lstm["val_acc"], label="CNN+LSTM", color="steelblue", linewidth=2)
ax.plot(history_cnn["val_acc"],  label="CNN only",  color="tomato",    linewidth=2,
        linestyle="--")
ax.set_title("Validation Accuracy: CNN+LSTM vs CNN only")
ax.set_xlabel("Epoch"); ax.set_ylabel("Accuracy")
ax.legend(); ax.grid(alpha=0.3)

# Plot 2: Sequence length ablation
ax = axes[1]
ax.bar([str(k)+" frames" for k in seq_results],
       list(seq_results.values()), color=["#5a9fd4", "#2b7cbf", "#1a4f7e"])
ax.set_title("Effect of Sequence Length (CNN+LSTM)")
ax.set_ylabel("Best Val Accuracy"); ax.set_ylim(0, 1)
for i, v in enumerate(seq_results.values()):
    ax.text(i, v + 0.01, f"{v:.3f}", ha="center", fontsize=11)

# Plot 3: Drop early frames
ax = axes[2]
ax.bar([f"Drop {k}" for k in drop_results],
       list(drop_results.values()), color=["#5dbe8a", "#e89a3c", "#d95f5f"])
ax.set_title("Effect of Removing Early Frames")
ax.set_ylabel("Best Val Accuracy"); ax.set_ylim(0, 1)
for i, v in enumerate(drop_results.values()):
    ax.text(i, v + 0.01, f"{v:.3f}", ha="center", fontsize=11)

plt.tight_layout()
plt.savefig("experiments.png", dpi=150, bbox_inches="tight")
plt.show()
print("Saved → experiments.png")

# Confusion matrix
cm = confusion_matrix(labels_true, preds_lstm)
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=[idx_to_class[i] for i in range(cfg.NUM_CLASSES)],
            yticklabels=[idx_to_class[i] for i in range(cfg.NUM_CLASSES)])
plt.title("Confusion Matrix – CNN+LSTM")
plt.xlabel("Predicted"); plt.ylabel("True")
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=150, bbox_inches="tight")
plt.show()
print("Saved → confusion_matrix.png")

# Classification report
print("\nClassification Report (CNN+LSTM):")
print(classification_report(
    labels_true, preds_lstm,
    target_names=[idx_to_class[i] for i in range(cfg.NUM_CLASSES)]
))

#Save model 
torch.save(best_model.state_dict(), "cnn_lstm_hmdb51.pth")
print("Model saved → cnn_lstm_hmdb51.pth")