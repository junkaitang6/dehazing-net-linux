import torch
import torch.nn as nn
import torchvision
import torch.backends.cudnn as cudnn
import torch.optim
import os
import sys
import argparse
import time
import numpy as np
from torchvision import transforms
import torch.nn.functional as F
#current_dir = os.path.dirname(os.path.abspath(__file__))
#sys.path.insert(0, current_dir)

# 检查数据加载脚本
try:
    import image_data_loader
except ImportError:
    print("Error: 找不到 image_data_loader.py，请确保数据加载脚本存在。")
# 导入模型定义文件
import lightdehazeNet

# 尝试导入改进版模型
try:
    from lightdehazeNet import LightDehaze_Net_Improved

    IMPROVED_MODEL_AVAILABLE = True
except ImportError:
    IMPROVED_MODEL_AVAILABLE = False
    print("Warning: LightDehaze_Net_Improved 未找到，将仅支持原始模型。")


# --- 辅助函数 ---
def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# 【关键修复】使用 isinstance 替代名字判断，避免 LargeKernelConv 报错
def weights_init(m):
    # 1. 卷积层初始化
    if isinstance(m, nn.Conv2d):
        nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
        if m.bias is not None:
            m.bias.data.fill_(0)

    # 2. 全连接层初始化
    elif isinstance(m, nn.Linear):
        nn.init.normal_(m.weight, 0, 0.01)
        nn.init.constant_(m.bias, 0)

    # 3. Norm 层初始化 (GroupNorm / BatchNorm)
    elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
        nn.init.constant_(m.weight, 1)
        nn.init.constant_(m.bias, 0)

    # 4. [新技巧] 如果你能访问到具体的 ResBlock (这需要改动代码结构遍历)，
    # 或者简单点，我们依靠 GroupNorm 的默认 1 初始化通常也够用了。
    # 鉴于你的网络较浅，上面的标准初始化已经足够。

def calculate_psnr(img1, img2):
    mse = torch.mean((img1 - img2) ** 2)
    if mse == 0:
        return float('inf')
    return 20 * torch.log10(1.0 / torch.sqrt(mse))


# --- 改进的 Loss 函数 ---
class CharbonnierLoss(nn.Module):
    """L1 Loss 的鲁棒变体，梯度更平滑，收敛更快"""

    def __init__(self, eps=1e-3):
        super(CharbonnierLoss, self).__init__()
        self.eps = eps

    def forward(self, x, y):
        diff = x - y
        loss = torch.mean(torch.sqrt(diff * diff + self.eps ** 2))
        return loss


class EdgeLoss(nn.Module):
    """边缘损失，强制恢复高频纹理"""

    def __init__(self):
        super(EdgeLoss, self).__init__()
        k = torch.Tensor([[0.05, 0.25, 0.4, 0.25, 0.05]])
        self.kernel = torch.matmul(k.t(), k).unsqueeze(0).repeat(3, 1, 1, 1)
        if torch.cuda.is_available():
            self.kernel = self.kernel.cuda()

    def laplacian_kernel(self, current):
        filtered = torch.nn.functional.conv2d(current, self.kernel, padding=2, groups=3)
        return filtered

    def forward(self, x, y):
        loss = torch.abs(self.laplacian_kernel(x) - self.laplacian_kernel(y))
        return torch.mean(loss)


# --- 模型选择逻辑 ---
def get_model(args):
    model_type = args.get("model_type")

    if model_type == "improved" and IMPROVED_MODEL_AVAILABLE:
        print("使用改进版 LightDehaze_Net_Improved (LargeKernel + Adaptive A)")
        model = LightDehaze_Net_Improved().cuda()
        model_name = "Improved_LDNet"
    else:
        print("使用原始 LightDehaze_Net")
        model = lightdehazeNet.LightDehaze_Net().cuda()
        model_name = "Original_LDNet"

    return model, model_name


# --- 训练主逻辑 ---
def train(args):
    import image_data_loader
    model, model_name = get_model(args)
    total_params = count_parameters(model)
    print(f"模型总参数数量: {total_params:,}")

    if args.get("pretrained_weights") and os.path.exists(args["pretrained_weights"]):
        print(f"加载预训练权重: {args['pretrained_weights']}")
        try:
            model.load_state_dict(torch.load(args["pretrained_weights"]), strict=False)
        except Exception as e:
            print(f"加载权重失败: {e}")

    model.apply(weights_init)

    batch_size = int(args.get("batch_size", 8))

    if not os.path.exists(args["train_original"]) or not os.path.exists(args["train_hazy"]):
        print("错误: 训练数据路径不存在！")
        return

    training_data = image_data_loader.hazy_data_loader(args["train_original"], args["train_hazy"])
    validation_data = image_data_loader.hazy_data_loader(args["train_original"], args["train_hazy"], mode="val")

    training_data_loader = torch.utils.data.DataLoader(training_data, batch_size=batch_size, shuffle=True,
                                                       num_workers=4, pin_memory=True)
    validation_data_loader = torch.utils.data.DataLoader(validation_data, batch_size=batch_size, shuffle=False,
                                                         num_workers=4, pin_memory=True)

    learning_rate = float(args["learning_rate"])
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-4)

    scheduler_type = args.get("scheduler", "step")
    epochs = int(args["epochs"])

    if scheduler_type == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-7)
    elif scheduler_type == "plateau":
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)
    else:
        step_size = int(args.get("lr_step", 20))
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=step_size, gamma=0.5)

    # 定义损失函数
    criterion_char = CharbonnierLoss().cuda()
    criterion_edge = EdgeLoss().cuda()
    print("使用混合损失: Charbonnier + 0.05 * Edge")

    os.makedirs("trained_weights", exist_ok=True)
    os.makedirs("training_data_captures", exist_ok=True)

    best_psnr = 0.0

    for epoch in range(epochs):
        # Warmup
        if epoch < 2:
            lr_scale = (epoch + 1) / 2
            for pg in optimizer.param_groups:
                pg['lr'] = learning_rate * lr_scale

        model.train()
        epoch_loss = 0
        epoch_psnr = 0

        for i, (hazefree, hazy) in enumerate(training_data_loader):
            hazefree = hazefree.cuda()
            hazy = hazy.cuda()

            optimizer.zero_grad()
            output = model(hazy)

            # 计算混合损失
            loss = criterion_char(output, hazefree) + 0.05 * criterion_edge(output, hazefree)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            epoch_loss += loss.item()
            with torch.no_grad():
                epoch_psnr += calculate_psnr(output, hazefree).item()

            if (i + 1) % 10 == 0:
                print(f"Epoch {epoch + 1}/{epochs}, Iter {i + 1}, Loss: {loss.item():.5f}")

        model.eval()
        val_psnr = 0
        with torch.no_grad():
            for j, (val_clean, val_hazy) in enumerate(validation_data_loader):
                val_clean = val_clean.cuda()
                val_hazy = val_hazy.cuda()
                val_out = model(val_hazy)
                val_psnr += calculate_psnr(val_out, val_clean).item()

                if j == 0:
                    torchvision.utils.save_image(torch.cat((val_hazy[:1], val_out[:1], val_clean[:1]), 0),
                                                 f"training_data_captures/epoch{epoch}_val.png")

        avg_val_psnr = val_psnr / len(validation_data_loader)
        print(
            f"Epoch {epoch + 1} 完成. Train Loss: {epoch_loss / len(training_data_loader):.4f}, Val PSNR: {avg_val_psnr:.2f}dB")

        if avg_val_psnr > best_psnr:
            best_psnr = avg_val_psnr
            torch.save(model.state_dict(), f"trained_weights/best_{model_name}.pth")
            print(f"  [Model Saved] 新的最佳模型!")

        if scheduler_type == "plateau":
            scheduler.step(1.0 / (avg_val_psnr + 1e-6))
        else:
            scheduler.step()

    torch.save(model.state_dict(), f"trained_weights/final_{model_name}.pth")
    print("训练结束.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_hazy", type=str, required=True)
    parser.add_argument("--train_original", type=str, required=True)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--learning_rate", type=float, default=0.001)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--model_type", type=str, default="improved")
    parser.add_argument("--scheduler", type=str, default="step")
    parser.add_argument("--lr_step", type=int, default=20)
    parser.add_argument("--pretrained_weights", type=str, default="")

    args = vars(parser.parse_args())
    train(args)