import cv2
import numpy as np
import random
from pathlib import Path

def random_gaussian_kernel_size():
    # Random odd kernel size between 3 and 11
    return random.choice([3, 5, 7, 9, 11])

def random_sigma():
    # Random sigma for Gaussian blur
    return random.uniform(0.5, 3.0)

def apply_gaussian_blur(img):
    k = random_gaussian_kernel_size()
    sigma = random_sigma()
    blurred = cv2.GaussianBlur(img, (k, k), sigmaX=sigma, sigmaY=sigma)
    return blurred, k, sigma

def downsample(img):
    # Downsample 480x480 → 96x96 (5x downscaling).
    return cv2.resize(img, (96, 96), interpolation=cv2.INTER_CUBIC)

def add_noise(img, mean=0, std=8):
    noise = np.random.normal(mean, std, img.shape).astype(np.float32)
    noisy = img.astype(np.float32) + noise
    noisy = np.clip(noisy, 0, 255).astype(np.uint8)
    return noisy

def process_image(input_path, output_folder):
    Path(output_folder).mkdir(parents=True, exist_ok=True)

    hr = cv2.imread(input_path)
    basename = Path(input_path).stem
    # Random Gaussian Blur
    blurred, k, sigma = apply_gaussian_blur(hr)
    # Downsample to 96×96
    down = downsample(blurred)
    # Add Gaussian Noise
    noisy = add_noise(down, mean=0, std=8)
    noise_path = f"{output_folder}/{basename}_step3_noise.png"
    cv2.imwrite(noise_path, noisy)
    print(f"Saved: {noise_path}")
    return noise_path