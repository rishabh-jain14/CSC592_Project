import argparse
import os
from PIL import Image

import torch
from torchvision import transforms

import models
from utils import make_coord
from test import batched_predict

import numpy as np
from osgeo import gdal
import sys

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', default='input.tif')
    parser.add_argument('--model')
    parser.add_argument('--scale')
    parser.add_argument('--gpu', default='0')
    args = parser.parse_args()

    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu

    scale_max = 3
    
    img_data = gdal.Open(args.input, gdal.GA_ReadOnly)
    
    low_geo_transform = list(img_data.GetGeoTransform())
    low_geo_transform[1] /= 3
    low_geo_transform[5] /= 3
    low_projection = img_data.GetProjection()
    w = img_data.RasterXSize
    h = img_data.RasterYSize
    img_arr = []
    
    for band_num in range(1, 4):
        band = img_data.GetRasterBand(band_num)
        band_data = band.ReadAsArray()
        bd = band_data[0:(h - h%100), 0:(w - w%100)]
        lower_value_low = np.percentile(bd, 1)
        upper_value_low = np.percentile(bd, 99)
        band_clipped_low = np.clip(bd, lower_value_low, upper_value_low)
        band_low = ((band_clipped_low - lower_value_low) / (upper_value_low - lower_value_low)) * 255.0
        img_arr.append(band_low)
        
    img_ll = np.array(img_arr).astype(np.uint8)
    total = img_ll.shape[1]*img_ll.shape[2]
    model = models.make(torch.load(args.model)['model'], load_sd=True).cuda()
    pred_final = np.empty((img_ll.shape[1]*3, img_ll.shape[2]*3, 3))
    
    for i in range(0, img_ll.shape[1], 100):
    
        print("Super Resolution of Landsat in progress: " + str((i*img_ll.shape[2]*100)/total) + "% completed")
        
        for j in range(0, img_ll.shape[2], 100):
        
            curr = img_ll[:, i:(i+100):, j:(j+100)]
            img = transforms.ToTensor()(curr)
            img = img.transpose(0, 1).transpose(1, 2)
            h = int(img.shape[-2] * int(args.scale))
            w = int(img.shape[-1] * int(args.scale))
            scale = h / img.shape[-2]
            coord = make_coord((h, w), flatten=False).cuda()
            cell = torch.ones(1,2).cuda()
            cell[:, 0] *= 2 / h
            cell[:, 1] *= 2 / w
            cell_factor = max(scale/scale_max, 1)
            pred = model(((img - 0.5) / 0.5).cuda().unsqueeze(0),coord.unsqueeze(0), cell_factor*cell).squeeze(0)
            pred = (pred * 0.5 + 0.5).clamp(0, 1).reshape(3, h, w).cpu()

            img_pred = np.array(transforms.ToPILImage()(pred)).astype(np.uint8)
            pred_final[3*i:3*i+300, 3*j:3*j+300, :] = img_pred
            
    driver = gdal.GetDriverByName('GTiff')
    output_ds = driver.Create(args.input[:-4] + '_super_res.tif', img_ll.shape[1]*3, img_ll.shape[2]*3, 3, gdal.GDT_Byte)
    output_ds.SetProjection(low_projection)
    output_ds.SetGeoTransform(low_geo_transform)
    for i in range(3):
        output_ds.GetRasterBand(i + 1).WriteArray(pred_final[:, :, i])
