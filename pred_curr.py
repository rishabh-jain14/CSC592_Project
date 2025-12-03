import argparse
import os
from PIL import Image
import torch
from torchvision import transforms
import models
from utils import make_coord
from test import batched_predict
import numpy as np
import sys
import matplotlib.pyplot as plt
import gc
from skimage import transform
from pre_process_stages import apply_gaussian_blur, downsample, add_noise


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', default='curr.npy')
    parser.add_argument('--model')
    parser.add_argument('--scale', type=int)
    parser.add_argument('--gpu', default='0')
    args = parser.parse_args()

    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu

    scale_max = 5
    img_i = np.load(args.input, allow_pickle=True).astype(np.float32)
    print("Original shape:", img_i.shape)
    blurred, k, sigma = apply_gaussian_blur(img_i)
    print(f"Applied Gaussian blur: kernel={k}, sigma={sigma:.3f}")
    img_lr = downsample(blurred)
    print("Downsampled LR shape:", img_lr.shape)
    img_lr_noisy = add_noise(img_lr, mean=0, std=8)
    print("Added Gaussian noise")
    img_in = img_lr_noisy.astype(np.float32) / 255.0
    print("Resized input shape:", img_in.shape)

    model = models.make(torch.load(args.model)['model'], load_sd=True).cuda()
    img = transforms.ToTensor()(img_in)
    print("Tensor shape:", img.shape)
    
    h = int(img.shape[1] * int(args.scale))
    w = int(img.shape[2] * int(args.scale))
    scale = h / img.shape[1]
    coord = make_coord((h, w), flatten=False).cuda()
    cell = torch.ones(1,2).cuda()
    cell[:, 0] *= 2 / h
    cell[:, 1] *= 2 / w
    cell_factor = max(scale, 1)
    
    pred = model(((img - 0.5) / 0.5).cuda().unsqueeze(0), coord.unsqueeze(0), cell_factor * cell).squeeze(0)
    pred = (pred * 0.5 + 0.5).clamp(0, 1).reshape(3, h, w).cpu()
    print("Prediction shape:", pred.shape)
       
    pred_f = np.transpose(pred.detach().numpy(), (1, 2, 0))
    pred_f = pred_f.astype(np.float32)
    out_name = args.input.split(".")[0] + f"_{args.scale}x_SRNO_DPP.npy"
    np.save(out_name, pred_f)
    print("Saved to:", out_name)
    print("Final shape:", pred_f.shape)
    print("Max:", pred_f.max(), "Min:", pred_f.min())