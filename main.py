import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import matplotlib
matplotlib.use('Agg')  # 使用非交互式后端
import matplotlib.pyplot as plt
import os

# Step 1: Create the modular addition dataset (不变)
def create_modular_addition_dataset(p, train_split=0.4, device='cpu'):
    """Creates a dataset for the modular addition task a + b mod p."""
    # ... (这部分代码完全不变) ...
    x = torch.arange(p)
    y = torch.arange(p)
    xx, yy = torch.meshgrid(x, y, indexing='ij')
    inputs = torch.stack([xx.flatten(), yy.flatten()], dim=1)
    labels = (xx.flatten() + yy.flatten()) % p

    inputs_one_hot = torch.cat([nn.functional.one_hot(inputs[:, i], num_classes=p) for i in range(inputs.shape[1])], dim=1).float()
    labels_one_hot = nn.functional.one_hot(labels, num_classes=p).float()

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

# Quadratic activation class (不变)
class Quadratic(nn.Module):
    """
    Implements the quadratic activation function σ(x) = x^2 as used in the paper's analysis.
    """
    def forward(self, x):
        return torch.pow(x, 2)

# GrokkingNet class (不变)
class GrokkingNet(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(GrokkingNet, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.activation = Quadratic()
        #self.activation = nn.ReLU()
        #self.layer_norm = nn.LayerNorm(hidden_size)
        self.fc2 = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        out = self.fc1(x)
        #out = self.layer_norm(out)
        out = self.activation(out)
        out = self.fc2(out)
        return out

# ==================== 关键修改部分 ====================

# 辅助函数：定义MSE损失
def mse_loss(outputs, labels, p):
    # 作者的MSE实现：对输出logits和one-hot标签同时进行零均值化
    # 我们的标签已经是one-hot了
    y_one_hot_zero_mean = labels - (1.0 / p)
    outputs_zero_mean = outputs - outputs.mean(dim=-1, keepdim=True)
    return nn.functional.mse_loss(outputs_zero_mean, y_one_hot_zero_mean)

# 辅助函数：定义准确率计算
def calculate_accuracy(outputs, labels):
    # `labels` 可能是 one-hot 向量 (for mse) 或 class indices (for cross_entropy)
    if labels.ndim == 2: # one-hot
        _, true_labels = torch.max(labels, 1)
    else: # class indices
        true_labels = labels
    _, predicted = torch.max(outputs.data, 1)
    correct = (predicted == true_labels).sum().item()
    total = labels.size(0)
    return correct, total

# Step 3: 修改 train_and_evaluate 函数
def train_and_evaluate(
    p=71,              
    hidden_size=2048,  
    lr=1e-3,           
    weight_decay=2e-4, 
    epochs=5000,
    train_split=0.4,   
    device=None,
    output_dir='./grokking_results',
    # --- 新增参数 ---
    loss_type='cross_entropy',  # 'cross_entropy' or 'mse'
    use_full_batch=False        # True or False
    ):
    """Trains the model and returns the training history."""
    
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    os.makedirs(output_dir, exist_ok=True)
    
    train_dataset, val_dataset = create_modular_addition_dataset(p, train_split, device)
    
    if use_full_batch:
        # 全批量模式：将所有数据放在一个批次中
        train_loader = DataLoader(train_dataset, batch_size=len(train_dataset), shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=len(val_dataset), shuffle=False)
        print("Using Full-Batch training mode.")
    else:
        # 小批量模式
        train_loader = DataLoader(train_dataset, batch_size=512, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=512, shuffle=False)
        print("Using Mini-Batch training mode.")

    input_size = 2 * p
    output_size = p
    model = GrokkingNet(input_size, hidden_size, output_size).to(device)
    
    # 根据 loss_type 选择损失函数
    if loss_type == 'cross_entropy':
        criterion = nn.CrossEntropyLoss()
        print("Using CrossEntropyLoss.")
    elif loss_type == 'mse':
        # 对于MSE，我们需要one-hot标签，而create_modular_addition_dataset已经提供了
        criterion = lambda outputs, labels: mse_loss(outputs, labels, p)
        print("Using MSE Loss.")
    else:
        raise ValueError("loss_type must be 'cross_entropy' or 'mse'")
        
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay) 

    history = {'epoch': [], 'train_loss': [], 'val_loss': [], 'train_acc': [], 'val_acc': []}

    print(f"\n{'='*60}\nStarting training...\n{'='*60}\n")

    # --- 训练循环修改 ---
    for epoch in range(epochs):
        model.train()
        
        # 遍历数据加载器（对于全批量，这个循环只执行一次）
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

        # --- 评估部分修改 ---
        # 每个epoch结束后进行一次完整的评估
        model.eval()
        total_train_loss, total_val_loss = 0, 0
        correct_train, total_train, correct_val, total_val = 0, 0, 0, 0
        
        with torch.no_grad():
            # 在整个训练集上评估
            for inputs, labels in train_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                total_train_loss += criterion(outputs, labels).item()
                c, t = calculate_accuracy(outputs, labels)
                correct_train += c
                total_train += t

            # 在整个验证集上评估
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                total_val_loss += criterion(outputs, labels).item()
                c, t = calculate_accuracy(outputs, labels)
                correct_val += c
                total_val += t

        history['epoch'].append(epoch + 1)
        history['train_loss'].append(total_train_loss / len(train_loader))
        history['val_loss'].append(total_val_loss / len(val_loader))
        history['train_acc'].append(100 * correct_train / total_train)
        history['val_acc'].append(100 * correct_val / total_val)

        if (epoch + 1) % 100 == 0:
            print(f"Epoch [{epoch+1}/{epochs}], "
                  f"Train Loss: {history['train_loss'][-1]:.4f}, "
                  f"Val Loss: {history['val_loss'][-1]:.4f}, "
                  f"Train Acc: {history['train_acc'][-1]:.2f}%, "
                  f"Val Acc: {history['val_acc'][-1]:.2f}%")
    
    model_path = os.path.join(output_dir, 'grokking_model.pth')
    torch.save(model.state_dict(), model_path)
    print(f"\nModel saved to {model_path}")
    
    return history

# plotting functions (不变)
def plot_history(history, output_dir='./grokking_results'):
    # ... (这部分代码完全不变) ...
    os.makedirs(output_dir, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    ax1.plot(history['epoch'], history['train_acc'], label='Train Accuracy', linewidth=2)
    ax1.plot(history['epoch'], history['val_acc'], label='Validation Accuracy', linewidth=2)
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Accuracy (%)', fontsize=12)
    ax1.set_title('Training and Validation Accuracy', fontsize=14, weight='bold')
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim(-5, 105)
    ax2.plot(history['epoch'], history['train_loss'], label='Train Loss', linewidth=2)
    ax2.plot(history['epoch'], history['val_loss'], label='Validation Loss', linewidth=2)
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('Loss', fontsize=12)
    ax2.set_title('Training and Validation Loss', fontsize=14, weight='bold')
    ax2.set_yscale('log')
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)
    plt.tight_layout()
    plot_path = os.path.join(output_dir, 'grokking_curves.png')
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.close(fig)

def plot_grokking_detailed(history, output_dir='./grokking_results'):
    # ... (这部分代码完全不变) ...
    os.makedirs(output_dir, exist_ok=True)
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))
    epochs = history['epoch']
    ax1.plot(epochs, history['train_acc'], label='Train Accuracy', linewidth=2, color='blue')
    ax1.plot(epochs, history['val_acc'], label='Validation Accuracy', linewidth=2, color='red')
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Accuracy (%)', fontsize=12)
    ax1.set_title('Accuracy Evolution (Grokking Phenomenon)', fontsize=14, weight='bold')
    ax1.legend(fontsize=11)
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim(-5, 105)
    ax2.plot(epochs, history['train_loss'], label='Train Loss', linewidth=2, color='blue')
    ax2.plot(epochs, history['val_loss'], label='Validation Loss', linewidth=2, color='red')
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('Loss (log scale)', fontsize=12)
    ax2.set_title('Loss Evolution', fontsize=14, weight='bold')
    ax2.set_yscale('log')
    ax2.legend(fontsize=11)
    ax2.grid(True, alpha=0.3)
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
    val_acc_derivative = np.gradient(history['val_acc'])
    ax4.plot(epochs, val_acc_derivative, linewidth=2, color='green')
    ax4.axhline(y=0, color='black', linestyle='--', alpha=0.5)
    ax4.set_xlabel('Epoch', fontsize=12)
    ax4.set_ylabel('Val Acc Change Rate (%/epoch)', fontsize=12)
    ax4.set_title('Validation Accuracy Improvement Rate', fontsize=14, weight='bold')
    ax4.grid(True, alpha=0.3)
    plt.tight_layout()
    plot_path = os.path.join(output_dir, 'grokking_detailed_analysis.png')
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.close(fig)

# ==================== 如何进行消融实验 ====================
if __name__ == '__main__':
    
    print("=" * 60)
    print("Grokking Ablation Study")
    print("=" * 60)
    
    # --- 实验 1: 你的原始成功复现 (小批量 + 交叉熵) ---
    print("\n--- Running Experiment 1: Mini-Batch + CrossEntropy (Your Original) ---\n")
    history_1 = train_and_evaluate(
        p=71,
        hidden_size=512,
        lr=1e-3,
        weight_decay=2e-4,
        epochs=5000,
        train_split=0.4,
        loss_type='cross_entropy',
        use_full_batch=False,
        output_dir='./results_exp1_minibatch_ce'
    )
    plot_history(history_1, output_dir='./results_exp1_minibatch_ce')
    plot_grokking_detailed(history_1, output_dir='./results_exp1_minibatch_ce')
    
    # --- 实验 2: 作者的环境 (全批量 + MSE) ---
    # 注意：为了让SGD/AdamW工作，需要调整超参数
    # 这里我们仍然使用Adam来对比训练模式的影响
    print("\n--- Running Experiment 2: Full-Batch + MSE (Author's Setup) ---\n")
    history_2 = train_and_evaluate(
        p=71,
        hidden_size=512,
        lr=1e-3, # Adam对学习率不那么敏感
        weight_decay=2e-4,
        epochs=5000,
        train_split=0.4,
        loss_type='mse',
        use_full_batch=True,
        output_dir='./results_exp2_fullbatch_mse'
    )
    plot_history(history_2, output_dir='./results_exp2_fullbatch_mse')
    plot_grokking_detailed(history_2, output_dir='./results_exp2_fullbatch_mse')
    
    # --- 实验 3: 消融实验 (小批量 + MSE) ---
    print("\n--- Running Experiment 3: Mini-Batch + MSE (Ablation) ---\n")
    history_3 = train_and_evaluate(
        p=71,
        hidden_size=512,
        lr=1e-3,
        weight_decay=2e-4,
        epochs=5000,
        train_split=0.4,
        loss_type='mse',
        use_full_batch=False,
        output_dir='./results_exp3_minibatch_mse'
    )
    plot_history(history_3, output_dir='./results_exp3_minibatch_mse')
    plot_grokking_detailed(history_3, output_dir='./results_exp3_minibatch_mse')
    
    print("\n" + "=" * 60)
    print("All experiments completed successfully!")
    print("=" * 60)