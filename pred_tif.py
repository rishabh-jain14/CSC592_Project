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
import matplotlib.pyplot as plt
import subprocess
import time


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', default='file_path.npy')
    parser.add_argument('--model')
    parser.add_argument('--scale', type=int)
    parser.add_argument('--gpu', default='0')
    args = parser.parse_args()

    os.environ['CUDA_VISIBLE_DEVICES'] = '0'
    
    scale_max = 5
    img_in = np.load(args.input)
    print("File Read Complete")
    
    model = models.make(torch.load(args.model)['model'], load_sd=True).cuda()
    
    pred_final = np.empty((img_in.shape[1]*args.scale, img_in.shape[2]*args.scale, 3))
    
    y_left = img_in.shape[1]%96
    x_left = img_in.shape[2]%96
    
    print("Final Shape of the NAIP Image: " + str(pred_final.shape))
    
    print("Amount of Space left from Prediction: " + str(img_in.shape[1]%96) + " from the right, " + str(img_in.shape[2]%96) + " from the bottom.")
    
    print("Checkpoint 1")
    
    for i in range(0, img_in.shape[1], 96):
    
        print("Processing: " + str((i//96)/(img_in.shape[1]//96)) + " done")
        
        for j in range(0, img_in.shape[2], 96):
        
            # Remove existing files for each iterations
            if os.path.exists("curr.npy"):
                os.remove("curr.npy")
            if os.path.exists("out.npy"):
                os.remove("out.npy")
                
            curr = img_in[:, i:(i+96), j:(j+96)]
            np.save("curr.npy", curr)
            
            command = "python pred_curr.py --input curr.npy " + " --model " + args.model + " --scale " + str(args.scale)
            result = subprocess.run(command, shell=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            if(result.returncode != 0):
                print(result.stdout)
                print(result.stderr)
            
            pred = np.load("out.npy", allow_pickle=True).astype(np.float32)
            
            pred_final[args.scale*i:args.scale*i+(96*args.scale), args.scale*j:args.scale*j+(96+args.scale), :] = pred
            time.sleep(5)
    
    print("Checkpoint 2")
    
    if(y_left != 0):
        for j in range(0, img_in.shape[2], 96):
        
            # Remove existing files for each iterations
            if os.path.exists("curr.npy"):
                os.remove("curr.npy")
            if os.path.exists("out.npy"):
                os.remove("out.npy")
                
            time.sleep(5)
            curr = img_in[:, img_in.shape[1]-96:img_in.shape[1], j:(j+96)]
            np.save("curr.npy", curr)
            
            command = "python pred_curr.py --input curr.npy " + " --model " + args.model + " --scale " + str(args.scale)
            result = subprocess.run(command, shell=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            if(result.returncode != 0):
                print(result.stdout)
                print(result.stderr)
            time.sleep(5)
            pred = np.load("out.npy", allow_pickle=True).astype(np.float32)
            
            pred_final[args.scale*(img_in.shape[1]-96):args.scale*(img_in.shape[1]-96) + (96*args.scale), args.scale*j:args.scale*j+(96*args.scale), :] = pred

    print("Checkpoint 3")
    
    if(x_left != 0):
        for i in range(0, img_in.shape[1], 96):
        
            # Remove existing files for each iterations
            if os.path.exists("curr.npy"):
                os.remove("curr.npy")
            if os.path.exists("out.npy"):
                os.remove("out.npy")
            time.sleep(5)
            curr = img_in[:, i:(i+96), img_in.shape[2]-96:img_in.shape[2]]
            np.save("curr.npy", curr)
            time.sleep(5)
            command = "python pred_curr.py --input curr.npy " + " --model " + args.model + " --scale " + str(args.scale)
            result = subprocess.run(command, shell=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            if(result.returncode != 0):
                print(result.stdout)
                print(result.stderr)
            
            pred = np.load("out.npy", allow_pickle=True).astype(np.float32)
            
            pred_final[args.scale*i:args.scale*i+(96*args.scale), args.scale*(img_in.shape[2]-96):args.scale*(img_in.shape[2]-96)+(96*args.scale), :] = pred
    
    print("Checkpoint 4")
    
    if(x_left != 0 and y_left != 0):
        if os.path.exists("curr.npy"):
            os.remove("curr.npy")
        if os.path.exists("out.npy"):
            os.remove("out.npy")
        time.sleep(5)
        curr = img_in[:, img_in.shape[1]-96:img_in.shape[1], img_in.shape[2]-96:img_in.shape[2]]
        np.save("curr.npy", curr)
        time.sleep(5)
        command = "python pred_curr.py --input curr.npy " + " --model " + args.model + " --scale " + str(args.scale)
        result = subprocess.run(command, shell=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if(result.returncode != 0):
            print(result.stdout)
            print(result.stderr)
        
        pred = np.load("out.npy", allow_pickle=True).astype(np.float32)
        
        pred_final[args.scale*(img_in.shape[1]-96):args.scale*(img_in.shape[1]-96) + (96*args.scale), args.scale*(img_in.shape[2]-96):args.scale*(img_in.shape[2]-96)+ + (96*args.scale), :] = pred
    
    print("Checkpoint 5 : Prediction Complete")
    
    # We have Maxar Super-Resolution Image from Sentinel now.
    np.save(args.input.split['.'][0]+"_"+args.scale+"_"+args.model+".npy", pred_final)
    print(pred_final)
    print(pred_final.shape)
    print(pred_final.max())
    print(pred_final.min())

    plt.imshow(pred_final)
    plt.title('RGB Image')
    plt.axis('off')
    plt.show()
        
        
        
        
        