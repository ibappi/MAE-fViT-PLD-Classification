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
from tqdm import tqdm

# Set device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Define the masking ratio
masking_ratio = 0.3  # Adjust as needed (30% of the patches will be masked)

# Transform for image pre-processing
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


# Initialize the ViT model (encoder)
class ViTMAE(nn.Module):
    def __init__(self):
        super(ViTMAE, self).__init__()
        self.encoder = timm.create_model('vit_base_patch16_224', pretrained=True)
        self.encoder.head = nn.Identity()  # Remove the classification head

        # The total output size for the decoder should be 3 * 224 * 224
        self.decoder = nn.Sequential(
            nn.Linear(self.encoder.num_features, 3 * 224 * 224),  # Correct output size
            nn.Unflatten(1, (3, 224, 224))  # Reshape to original image size
        )

        # Classification head for fine-tuning
        self.classification_head = nn.Linear(self.encoder.num_features, 4)

    def forward(self, x, is_fine_tuning=False):
        x = self.encoder(x)  # Get features from encoder
        # print(f"Shape after encoder: {x.shape}")  # Check encoder output shape
        if is_fine_tuning:
            return self.classification_head(x)  # Directly use the features for classification
        else:
            x = self.decoder(x)  # Reconstruct the image using the decoder
            # print(f"Shape after decoder: {x.shape}")  # Check decoder output shape

        return x


model = ViTMAE().to(device)

# Masking function
def mask_patches(images):
    batch_size, _, height, width = images.shape
    num_patches = (height // 16) * (width // 16)  # Assuming 16x16 patches
    num_to_mask = int(masking_ratio * num_patches)

    masked_images = images.clone()
    for i in range(batch_size):
        # Randomly select patches to mask
        mask_indices = np.random.choice(num_patches, num_to_mask, replace=False)
        for idx in mask_indices:
            row = idx // (width // 16)
            col = idx % (width // 16)
            masked_images[i, :, row * 16:(row + 1) * 16, col * 16:(col + 1) * 16] = 0  # Set masked patch to zero

    return masked_images


# Loss/optimizer for MAE
criterion = nn.MSELoss()  # Loss for reconstruction
optimizer = optim.Adam(model.parameters(), lr=1e-4)


# Train model function (for MAE)
def train_mae_model(model, train_loader, criterion, optimizer, num_epochs=5):
    mae_loss_history = []

    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0

        # Add tqdm for visualizing batch progress within each epoch
        with tqdm(total=len(train_loader), desc=f"MAE Epoch [{epoch + 1}/{num_epochs}]", unit="batch") as pbar:
            for inputs, _ in train_loader:  # We don't need labels for MAE training
                inputs = inputs.to(device)
                masked_inputs = mask_patches(inputs)

                optimizer.zero_grad()
                outputs = model(masked_inputs)
                loss = criterion(outputs, inputs)  # Loss based on reconstruction
                loss.backward()
                optimizer.step()

                running_loss += loss.item() * inputs.size(0)
                pbar.update(1)  # Update TQDM progress bar for each batch

        epoch_loss = running_loss / len(train_loader.dataset)  # Average loss per epoch
        mae_loss_history.append(epoch_loss)
        print(f'Epoch [{epoch + 1}/{num_epochs}], MAE Loss: {epoch_loss:.4f}')

    return mae_loss_history


# Fine-tuning for classification
def fine_tune_model(model, train_loader, val_loader, criterion, optimizer, num_epochs=10):
    model.to(device)
    criterion = nn.CrossEntropyLoss()  # Use cross-entropy for classification

    train_loss_history = []
    val_loss_history = []

    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0

        # Add tqdm for visualizing batch progress within each epoch
        with tqdm(total=len(train_loader), desc=f"Fine-Tuning Epoch [{epoch + 1}/{num_epochs}]", unit="batch") as pbar:
            for inputs, labels in train_loader:
                inputs, labels = inputs.to(device), labels.to(device)

                optimizer.zero_grad()
                outputs = model(inputs, is_fine_tuning=True)  # Pass the flag here
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()

                running_loss += loss.item() * inputs.size(0)
                pbar.update(1)  # Update TQDM progress bar for each batch

        epoch_loss = running_loss / len(train_loader.dataset)
        train_loss_history.append(epoch_loss)

        # Validate the model
        val_loss = validate_model(model, val_loader, criterion)
        val_loss_history.append(val_loss)

        print(f'Epoch [{epoch + 1}/{num_epochs}], Train Loss: {epoch_loss:.4f}, Validation Loss: {val_loss:.4f}')

    return train_loss_history, val_loss_history


# Validation function
def validate_model(model, val_loader, criterion):
    model.eval()
    running_loss = 0.0

    with torch.no_grad():
        for inputs, labels in val_loader:
            inputs, labels = inputs.to(device), labels.to(device)

            outputs = model(inputs, is_fine_tuning=True)  # Ensure `is_fine_tuning=True`
            loss = criterion(outputs, labels)

            running_loss += loss.item() * inputs.size(0)

    return running_loss / len(val_loader.dataset)


# Evaluate the model
def evaluate_model(model, val_loader):
    model.eval()
    y_true = []
    y_pred = []

    with torch.no_grad():
        for inputs, labels in val_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs, is_fine_tuning=True)  # Pass the fine-tuning flag
            _, preds = torch.max(outputs, 1)  # Get class predictions

            y_true.extend(labels.cpu().numpy())
            y_pred.extend(preds.cpu().numpy())

    # Check if y_true and y_pred are both 1D arrays of class labels
    y_true = np.array(y_true).flatten()
    y_pred = np.array(y_pred).flatten()

    # Calculate evaluation metrics
    accuracy = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, average='weighted')
    precision = precision_score(y_true, y_pred, average='weighted')
    recall = recall_score(y_true, y_pred, average='weighted')
    cm = confusion_matrix(y_true, y_pred)

    return accuracy, f1, precision, recall, cm


# Plotting function for losses
def plot_losses(mae_loss, train_loss, val_loss):
    plt.figure(figsize=(12, 5))

    # Plot MAE loss
    plt.subplot(1, 2, 1)
    plt.plot(mae_loss, label='MAE Loss', color='orange')
    plt.title('Masked Autoencoder Loss')
    plt.xlabel('Iteration')
    plt.ylabel('Loss')
    plt.legend()

    # Plot training and validation loss
    plt.subplot(1, 2, 2)
    plt.plot(train_loss, label='Train Loss', color='blue')
    plt.plot(val_loss, label='Validation Loss', color='green')
    plt.title('Training and Validation Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()

    plt.tight_layout()
    plt.show()


# Train the MAE model
mae_loss_history = train_mae_model(model, train_loader, criterion, optimizer, num_epochs=10)

# Fine-tune the model for classification
train_loss_history, val_loss_history = fine_tune_model(model, train_loader, val_loader, criterion, optimizer,
                                                       num_epochs=10)

# Evaluate the model
accuracy, f1, precision, recall, cm = evaluate_model(model, val_loader)
print(f'Accuracy: {accuracy:.4f}, F1 Score: {f1:.4f}, Precision: {precision:.4f}, Recall: {recall:.4f}')

# Plot the losses
plot_losses(mae_loss_history, train_loss_history, val_loss_history)


# Plot the confusion matrix
def plot_cm(cm, class_names):
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
    plt.title('Confusion Matrix')
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.show()

plot_cm(cm, class_names=pdataset.classes)

# Epoch [150/150], MAE Loss: 0.0654
# Accuracy: 0.9761, F1 Score: 0.9761, Precision: 0.9774, Recall: 0.9761
# ResNet152, Inception Netv3, EfficientNet, MobileNetv3 Transformer, and ViT (Accuracy: 0, F1 Score: 0, Precision: 0, Recall: 0)