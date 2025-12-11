import torch
import torchvision.transforms as tfs
from PIL import Image
import numpy as np
import argparse
import os
from skimage.metrics import peak_signal_noise_ratio as psnr_loss
from skimage.metrics import structural_similarity as ssim_loss

from lightdehazeNet import LightDehaze_Net_Improved


def get_args():
    parser = argparse.ArgumentParser(description='LightDehazeNet Inference & Evaluation')
    parser.add_argument('--hazy', type=str, required=True, help='Path to input hazy image')
    parser.add_argument('--gt', type=str, required=True, help='Path to ground truth (clean) image')
    parser.add_argument('--weights', type=str, required=True, help='Path to .pth model weights')
    parser.add_argument('--output', type=str, default='result.png', help='Path to save the result image')
    parser.add_argument('--cpu', action='store_true', help='Force usage of CPU')
    return parser.parse_args()


def load_image(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Image not found at {path}")
    img = Image.open(path).convert('RGB')
    return img


def tensor_to_img(tensor):
    img = tensor.cpu().detach().numpy().transpose(1, 2, 0)
    img = np.clip(img, 0, 1)
    return img


def calculate_metrics(img_pred, img_gt):

    if img_pred.shape != img_gt.shape:
        print(f"Warning: Dimensions mismatch. Pred: {img_pred.shape}, GT: {img_gt.shape}. Resizing GT to match Pred.")
        import cv2
        img_gt = cv2.resize(img_gt, (img_pred.shape[1], img_pred.shape[0]))

    psnr = psnr_loss(img_gt, img_pred, data_range=1.0)

    ssim = ssim_loss(img_gt, img_pred, data_range=1.0, channel_axis=2)

    return psnr, ssim


def main():
    args = get_args()

    device = 'cuda' if torch.cuda.is_available() and not args.cpu else 'cpu'
    print(f"Running on: {device}")

    print(f"Loading model from {args.weights}...")
    net = LightDehaze_Net_Improved().to(device)

    try:
        checkpoint = torch.load(args.weights, map_location=device)
        if isinstance(checkpoint, dict) and 'state_dict' in checkpoint:
            state_dict = checkpoint['state_dict']
        else:
            state_dict = checkpoint

        net.load_state_dict(state_dict)
    except Exception as e:
        print(f"Error loading weights: {e}")
        from collections import OrderedDict
        new_state_dict = OrderedDict()
        for k, v in state_dict.items():
            name = k[7:] if k.startswith('module.') else k
            new_state_dict[name] = v
        net.load_state_dict(new_state_dict)

    net.eval()


    hazy_img = load_image(args.hazy)
    gt_img = load_image(args.gt)
    input_tensor = tfs.ToTensor()(hazy_img).unsqueeze(0).to(device)

    with torch.no_grad():
        clean_tensor = net(input_tensor)

    pred_np = tensor_to_img(clean_tensor.squeeze(0))
    gt_np = tensor_to_img(tfs.ToTensor()(gt_img))

    save_img = (pred_np * 255).astype(np.uint8)
    Image.fromarray(save_img).save(args.output)
    print(f"Dehazed image saved to: {args.output}")

    psnr, ssim = calculate_metrics(pred_np, gt_np)

    print("-" * 30)
    print(f"Evaluation Metrics:")
    print(f"PSNR: {psnr:.4f} dB")
    print(f"SSIM: {ssim:.4f}")
    print("-" * 30)


if __name__ == "__main__":
    main()