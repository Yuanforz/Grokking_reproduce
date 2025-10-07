import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import matplotlib
matplotlib.use('Agg')  # 使用非交互式后端
import matplotlib.pyplot as plt
import os

# Step 1: Create the modular addition dataset (parameters aligned with paper)
def create_modular_addition_dataset(p, train_split=0.4, device='cpu'):
    """Creates a dataset for the modular addition task a + b mod p."""
    x = torch.arange(p)
    y = torch.arange(p)
    xx, yy = torch.meshgrid(x, y, indexing='ij')
    inputs = torch.stack([xx.flatten(), yy.flatten()], dim=1)
    labels = (xx.flatten() + yy.flatten()) % p

    # One-hot encode the inputs and labels
    inputs_one_hot = torch.cat([nn.functional.one_hot(inputs[:, i], num_classes=p) for i in range(inputs.shape[1])], dim=1).float()
    labels_one_hot = nn.functional.one_hot(labels, num_classes=p).float()

    # Split into training and validation sets
    num_samples = inputs_one_hot.shape[0]
    num_train = int(num_samples * train_split)
    indices = torch.randperm(num_samples)

    train_indices = indices[:num_train]
    val_indices = indices[num_train:]

    train_inputs = inputs_one_hot[train_indices]
    train_labels = labels_one_hot[train_indices]
    val_inputs = inputs_one_hot[val_indices]
    val_labels = labels_one_hot[val_indices]
    
    print(f"Total samples: {num_samples}, Training samples: {len(train_indices)}, Validation samples: {len(val_indices)}")

    return (TensorDataset(train_inputs, train_labels),
            TensorDataset(val_inputs, val_labels))

# 关键修正1: 定义二次激活函数
class Quadratic(nn.Module):
    """
    Implements the quadratic activation function σ(x) = x^2 as used in the paper's analysis.
    """
    def forward(self, x):
        return torch.pow(x, 2)

# Step 2: Define the 2-layer neural network with the correct activation
class GrokkingNet(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(GrokkingNet, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        # 关键修正1: 使用二次激活函数
        self.activation = Quadratic()
        #self.activation = nn.ReLU()
        self.layer_norm = nn.LayerNorm(hidden_size)
        self.fc2 = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        out = self.fc1(x)
        #out = self.layer_norm(out)
        out = self.activation(out)
        out = self.fc2(out)
        return out

# Step 3: Train the model with parameters aligned with the paper
def train_and_evaluate(
    p=71,               # 关键修正2: Modulo M=71
    hidden_size=2048,   # 关键修正3: Hidden size K=2048
    lr=1e-3,            # 学习率保持为 0.001 (一个合理值)
    weight_decay=2e-4,  # 关键修正4: Weight decay η=0.0002
    epochs=5000,
    train_split=0.4,    # 关键修正5: 40% training split
    device=None,
    output_dir='./grokking_results'
    ):
    """Trains the model and returns the training history."""
    
    # 自动选择设备
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    train_dataset, val_dataset = create_modular_addition_dataset(p, train_split, device)
    # 使用更大的batch size以稳定训练
    train_loader = DataLoader(train_dataset, batch_size=512, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=512, shuffle=False)

    input_size = 2 * p
    output_size = p
    model = GrokkingNet(input_size, hidden_size, output_size).to(device)
    
    criterion = nn.CrossEntropyLoss()
    # 关键修正4: 在Optimizer中加入 weight_decay
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay) 
    #optimizer = optim.SGD(model.parameters(), lr=lr, weight_decay=weight_decay,momentum=0.9)

    history = {
        'epoch': [], 'train_loss': [], 'val_loss': [], 'train_acc': [], 'val_acc': []
    }

    print(f"\n{'='*60}")
    print(f"Starting training with parameters:")
    print(f"  Modulo p: {p}")
    print(f"  Hidden size: {hidden_size}")
    print(f"  Learning rate: {lr}")
    print(f"  Weight decay: {weight_decay}")
    print(f"  Training split: {train_split}")
    print(f"  Total epochs: {epochs}")
    print(f"{'='*60}\n")

    for epoch in range(epochs):
        model.train()
        train_loss, correct_train, total_train = 0.0, 0, 0
        for inputs, labels in train_loader:
            # 将数据移到设备上
            inputs, labels = inputs.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            _, true_labels = torch.max(labels, 1)
            total_train += labels.size(0)
            correct_train += (predicted == true_labels).sum().item()

        model.eval()
        val_loss, correct_val, total_val = 0.0, 0, 0
        with torch.no_grad():
            for inputs, labels in val_loader:
                # 将数据移到设备上
                inputs, labels = inputs.to(device), labels.to(device)
                
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                val_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                _, true_labels = torch.max(labels, 1)
                total_val += labels.size(0)
                correct_val += (predicted == true_labels).sum().item()

        history['epoch'].append(epoch + 1)
        history['train_loss'].append(train_loss / len(train_loader))
        history['val_loss'].append(val_loss / len(val_loader))
        history['train_acc'].append(100 * correct_train / total_train)
        history['val_acc'].append(100 * correct_val / total_val)

        if (epoch + 1) % 100 == 0:
            print(f"Epoch [{epoch+1}/{epochs}], "
                  f"Train Loss: {train_loss/len(train_loader):.4f}, "
                  f"Val Loss: {val_loss/len(val_loader):.4f}, "
                  f"Train Acc: {100 * correct_train / total_train:.2f}%, "
                  f"Val Acc: {100 * correct_val / total_val:.2f}%")
    
    # 保存模型
    model_path = os.path.join(output_dir, 'grokking_model.pth')
    torch.save(model.state_dict(), model_path)
    print(f"\nModel saved to {model_path}")
    
    return history

def plot_history(history, output_dir='./grokking_results'):
    """Plots the training and validation accuracy and loss, and saves to file."""
    os.makedirs(output_dir, exist_ok=True)
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))

    # Plot accuracy
    ax1.plot(history['epoch'], history['train_acc'], label='Train Accuracy', linewidth=2)
    ax1.plot(history['epoch'], history['val_acc'], label='Validation Accuracy', linewidth=2)
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Accuracy (%)', fontsize=12)
    ax1.set_title('Training and Validation Accuracy', fontsize=14, weight='bold')
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim(-5, 105)

    # Plot loss
    ax2.plot(history['epoch'], history['train_loss'], label='Train Loss', linewidth=2)
    ax2.plot(history['epoch'], history['val_loss'], label='Validation Loss', linewidth=2)
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('Loss', fontsize=12)
    ax2.set_title('Training and Validation Loss', fontsize=14, weight='bold')
    ax2.set_yscale('log')  # 使用对数坐标更清晰
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    
    # 保存图片
    plot_path = os.path.join(output_dir, 'grokking_curves.png')
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    print(f"Plot saved to {plot_path}")
    plt.close(fig)

def plot_grokking_detailed(history, output_dir='./grokking_results'):
    """
    生成更详细的Grokking现象可视化图
    """
    os.makedirs(output_dir, exist_ok=True)
    
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))
    
    epochs = history['epoch']
    
    # 1. Accuracy over time
    ax1.plot(epochs, history['train_acc'], label='Train Accuracy', linewidth=2, color='blue')
    ax1.plot(epochs, history['val_acc'], label='Validation Accuracy', linewidth=2, color='red')
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Accuracy (%)', fontsize=12)
    ax1.set_title('Accuracy Evolution (Grokking Phenomenon)', fontsize=14, weight='bold')
    ax1.legend(fontsize=11)
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim(-5, 105)
    
    # 2. Loss over time (log scale)
    ax2.plot(epochs, history['train_loss'], label='Train Loss', linewidth=2, color='blue')
    ax2.plot(epochs, history['val_loss'], label='Validation Loss', linewidth=2, color='red')
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('Loss (log scale)', fontsize=12)
    ax2.set_title('Loss Evolution', fontsize=14, weight='bold')
    ax2.set_yscale('log')
    ax2.legend(fontsize=11)
    ax2.grid(True, alpha=0.3)
    
    # 3. Generalization Gap (Val Acc - Train Acc)
    gen_gap = np.array(history['val_acc']) - np.array(history['train_acc'])
    ax3.plot(epochs, gen_gap, linewidth=2, color='purple')
    ax3.axhline(y=0, color='black', linestyle='--', alpha=0.5)
    ax3.set_xlabel('Epoch', fontsize=12)
    ax3.set_ylabel('Generalization Gap (%)', fontsize=12)
    ax3.set_title('Generalization Gap (Val Acc - Train Acc)', fontsize=14, weight='bold')
    ax3.grid(True, alpha=0.3)
    ax3.fill_between(epochs, 0, gen_gap, where=(gen_gap>=0), alpha=0.3, color='green', label='Good Generalization')
    ax3.fill_between(epochs, 0, gen_gap, where=(gen_gap<0), alpha=0.3, color='red', label='Overfitting')
    ax3.legend(fontsize=10)
    
    # 4. Validation Accuracy Derivative (rate of improvement)
    val_acc_derivative = np.gradient(history['val_acc'])
    ax4.plot(epochs, val_acc_derivative, linewidth=2, color='green')
    ax4.axhline(y=0, color='black', linestyle='--', alpha=0.5)
    ax4.set_xlabel('Epoch', fontsize=12)
    ax4.set_ylabel('Val Acc Change Rate (%/epoch)', fontsize=12)
    ax4.set_title('Validation Accuracy Improvement Rate', fontsize=14, weight='bold')
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # 保存图片
    plot_path = os.path.join(output_dir, 'grokking_detailed_analysis.png')
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    print(f"Detailed analysis plot saved to {plot_path}")
    plt.close(fig)

# === 执行说明 ===
if __name__ == '__main__':
    # 警告: 以下参数与论文一致，但计算量巨大！
    # hidden_size=2048 会占用大量内存和计算时间。
    # 在普通个人电脑上可能需要很长时间才能完成5000个epoch。
    # 为了快速验证，可以适当减小 hidden_size 或 epochs，但这将偏离论文的设置。
    
    print("=" * 60)
    print("Grokking Experiment - Paper Replication")
    print("=" * 60)
    
    # 运行实验
    history = train_and_evaluate(
        p=71,
        hidden_size=2048,
        # lr=1e-1,
        # weight_decay=1e-3,
        lr = 1e-3,
        weight_decay=2e-4,
        epochs=5000,
        train_split=0.4,
        output_dir='./grokking_results'
    )
    
    # 生成可视化
    print("\nGenerating visualizations...")
    plot_history(history, output_dir='./grokking_results')
    plot_grokking_detailed(history, output_dir='./grokking_results')
    
    print("\n" + "=" * 60)
    print("Experiment completed successfully!")
    print(f"Results saved to ./grokking_results/")
    print("=" * 60)