import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
import timm
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, accuracy_score, f1_score, precision_score, recall_score
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# Set GPU
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Transform
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# Load the dataset
pdataset = datasets.ImageFolder(root='./Potato_dataset', transform=transform)

# Split the dataset
train_data, valid_data = train_test_split(list(range(len(pdataset))), test_size=0.2, stratify=pdataset.targets,
                                          random_state=42)
train_dataset = Subset(pdataset, train_data)
valid_dataset = Subset(pdataset, valid_data)

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=0)
val_loader = DataLoader(valid_dataset, batch_size=32, shuffle=False, num_workers=0)


# Define Masked Autoencoder model
class MAE(nn.Module):
    def __init__(self, encoder, mask_ratio=0.75, embed_dim=768, patch_size=16, image_size=224):
        super(MAE, self).__init__()
        self.encoder = encoder
        self.mask_ratio = mask_ratio
        self.patch_size = patch_size
        self.num_patches = (image_size // patch_size) ** 2
        self.patch_embed = nn.Linear(3 * patch_size * patch_size, embed_dim)
        self.decoder = nn.Sequential(
            nn.Linear(embed_dim, 3 * patch_size * patch_size),
            nn.Sigmoid()
        )

    def forward(self, x):
        batch_size = x.size(0)

        # Convert the image to patches
        x = self.to_patches(x)  # Shape: (batch_size, num_patches, patch_dim)
        print(f"Shape of x after patching: {x.shape}")

        # Generate mask and apply it
        mask = self.generate_mask(batch_size, device=x.device)  # Shape: (batch_size, num_patches)
        print(f"Shape of mask: {mask.shape}")

        # Mask application: Keep only visible patches
        x_visible = x[mask]  # Shape after masking

        # Skip the encoder's patch embedding if x_visible is already patchified
        encoded_visible = self.encoder.forward_features(x_visible)

        # Prepare full image patches with masked and encoded visible patches
        reconstructed_patches = torch.zeros_like(x)  # Full set of patches initialized to zeros
        reconstructed_patches[mask] = encoded_visible.view(-1, encoded_visible.size(-1))

        # Decode to reconstruct the full image
        decoded_image = self.decoder(reconstructed_patches)
        return decoded_image, x  # Output: decoded and original patches for reconstruction loss

    def to_patches(self, x):
        # Convert image to patches
        B, C, H, W = x.shape
        x = x.view(B, C, self.num_patches, -1)
        x = x.permute(0, 2, 1, 3).contiguous().view(B, self.num_patches, -1)
        return x

    def generate_mask(self, batch_size, device):
        mask = torch.rand(batch_size, self.num_patches, device=device) < (1 - self.mask_ratio)
        return mask


# Initialize the ViT model for MAE
vit_encoder = timm.create_model('vit_base_patch16_224', pretrained=True,
                                num_classes=0)  # No classification head for MAE
mae_model = MAE(encoder=vit_encoder).to(device)

# MAE Pre-training setup
mae_criterion = nn.MSELoss()
mae_optimizer = optim.Adam(mae_model.parameters(), lr=1e-4)


# MAE Pre-training function
def pretrain_mae(model, train_loader, criterion, optimizer, num_epochs=5):
    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        for inputs, _ in train_loader:
            inputs = inputs.to(device)
            optimizer.zero_grad()

            # MAE forward pass
            reconstructed, original = model(inputs)
            loss = criterion(reconstructed, original)  # Reconstruction loss
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * inputs.size(0)

        epoch_loss = running_loss / len(train_loader.dataset)
        print(f'MAE Pre-training - Epoch {epoch + 1}/{num_epochs}, Loss: {epoch_loss:.4f}')
    print("MAE pre-training complete.")


# Fine-tuning with classification head
class ViTWithClassificationHead(nn.Module):
    def __init__(self, encoder, num_classes=4):
        super(ViTWithClassificationHead, self).__init__()
        self.encoder = encoder
        self.classifier = nn.Linear(768, num_classes)  # Adjust embedding dim as necessary

    def forward(self, x):
        x = self.encoder(x)
        x = self.classifier(x[:, 0])  # Use the [CLS] token for classification
        return x


# Instantiate and fine-tune
pretrain_mae(mae_model, train_loader, mae_criterion, mae_optimizer, num_epochs=5)
fine_tune_model = ViTWithClassificationHead(encoder=mae_model.encoder).to(device)

# Fine-tuning setup
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(fine_tune_model.parameters(), lr=1e-4)


# Train the model
def train_model(model, train_loader, val_loader, criterion, optimizer, num_epochs=10):
    train_loss_history = []
    val_loss_history = []

    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0

        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * inputs.size(0)

        epoch_loss = running_loss / len(train_loader.dataset)
        train_loss_history.append(epoch_loss)

        val_loss = validate_model(model, val_loader, criterion)
        val_loss_history.append(val_loss)

        print(f'Epoch {epoch + 1}/{num_epochs}, Train Loss: {epoch_loss:.4f}, Validation Loss: {val_loss:.4f}')

    return train_loss_history, val_loss_history


# Validation function
def validate_model(model, val_loader, criterion):
    model.eval()
    running_loss = 0.0

    with torch.no_grad():
        for inputs, labels in val_loader:
            inputs, labels = inputs.to(device), labels.to(device)

            outputs = model(inputs)
            loss = criterion(outputs, labels)

            running_loss += loss.item() * inputs.size(0)

    return running_loss / len(val_loader.dataset)


# Evaluation function
def evaluate_model(model, val_loader):
    model.eval()
    y_true = []
    y_pred = []

    with torch.no_grad():
        for inputs, labels in val_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)

            y_true.extend(labels.cpu().numpy())
            y_pred.extend(preds.cpu().numpy())

    accuracy = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, average='weighted')
    precision = precision_score(y_true, y_pred, average='weighted')
    recall = recall_score(y_true, y_pred, average='weighted')
    cm = confusion_matrix(y_true, y_pred)

    return accuracy, f1, precision, recall, cm, y_true, y_pred


# Plotting functions
def plot_loss(train_loss, val_loss):
    plt.figure(figsize=(8, 6))
    plt.plot(train_loss, label='Train Loss')
    plt.plot(val_loss, label='Validation Loss')
    plt.title('Training and Validation Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.show()


def plot_cm(cm, class_names):
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
    plt.title('Confusion Matrix')
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.show()


def plot_actual_vs_predicted_scatter(y_true, y_pred, class_names):
    plt.figure(figsize=(8, 8))
    plt.scatter(y_true, y_pred, alpha=0.5)
    plt.plot([min(y_true), max(y_true)], [min(y_true), max(y_true)], 'r--', lw=2)
    plt.xlabel("Actual Labels")
    plt.ylabel("Predicted Labels")
    plt.title("Actual vs. Predicted Labels (Scatter Plot)")
    plt.xticks(ticks=range(len(class_names)), labels=class_names, rotation=45)
    plt.yticks(ticks=range(len(class_names)), labels=class_names, rotation=45)
    plt.grid()
    plt.show()


def plot_actual_vs_predicted_line(y_true, y_pred, class_names):
    plt.figure(figsize=(10, 6))
    plt.plot(y_true, label='Actual', marker='o')
    plt.plot(y_pred, label='Predicted', marker='x')
    plt.title("Actual vs. Predicted Labels (Line Plot)")
    plt.xlabel("Samples")
    plt.ylabel("Labels")
    plt.xticks(ticks=range(len(class_names)), labels=class_names, rotation=45)
    plt.legend()
    plt.show()


# Training and evaluation
train_loss, val_loss = train_model(fine_tune_model, train_loader, val_loader, criterion, optimizer, num_epochs=10)
accuracy, f1, precision, recall, cm, y_true, y_pred = evaluate_model(fine_tune_model, val_loader)

# Plot results
plot_loss(train_loss, val_loss)
plot_cm(cm, pdataset.classes)
plot_actual_vs_predicted_scatter(y_true, y_pred, pdataset.classes)
plot_actual_vs_predicted_line(y_true, y_pred, pdataset.classes)

# Print metrics
print(f"Accuracy: {accuracy:.4f}, F1 Score: {f1:.4f}, Precision: {precision:.4f}, Recall: {recall:.4f}")
