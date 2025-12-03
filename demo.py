import argparse
import os
from PIL import Image

import torch
from torchvision import transforms

import models
from utils import make_coord
from test import batched_predict


#if __name__ == '__main__':
    #parser = argparse.ArgumentParser()
    #parser.add_argument('--input', default='input.png')
    #parser.add_argument('--model')
    #parser.add_argument('--scale')
    #parser.add_argument('--output', default='output.png')
    #parser.add_argument('--gpu', default='0')
    #args = parser.parse_args()

    #os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu

    #scale_max = 30
    
    #img = transforms.ToTensor()(Image.open(args.input).convert('RGB'))
    #model = models.make(torch.load(args.model)['model'], load_sd=True).cuda()
    #h = int(img.shape[-2] * int(args.scale))
    #w = int(img.shape[-1] * int(args.scale))
    #scale = h / img.shape[-2]
    #coord = make_coord((h, w), flatten=False).cuda()
    #cell = torch.ones(1,2).cuda()
    #cell[:, 0] *= 2 / h
    #cell[:, 1] *= 2 / w
    
    #cell_factor = max(scale/scale_max, 1)
    #pred = batched_predict(model, ((img - 0.5) / 0.5).cuda().unsqueeze(0), coord.unsqueeze(0), cell_factor*cell, bsize=100).squeeze(0)
    # pred = model(((img - 0.5) / 0.5).cuda().unsqueeze(0),coord.unsqueeze(0), cell_factor*cell).squeeze(0)
    #pred = (pred * 0.5 + 0.5).clamp(0, 1).reshape(3, h, w).cpu()
    #transforms.ToPILImage()(pred).save(args.output)

import numpy as np
from osgeo import gdal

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
    img_arr = []
    for band_num in range(1, 4):
        band = img_data.GetRasterBand(band_num)
        band_data = band.ReadAsArray()
        img_arr.append(band_data)
    #img_ll = np.transpose(np.array(img_arr).astype(np.uint8), (2, 0, 1))
    img_ll = np.array(img_arr).astype(np.uint8)
    print(img_ll.shape)
    
    img = transforms.ToTensor()(img_ll)
    print(img)
    print(img.shape)
    img = img.transpose(0, 1).transpose(1, 2)
    print(img)
    print(img.shape)
    model = models.make(torch.load(args.model)['model'], load_sd=True).cuda()
    h = int(img.shape[-2] * int(args.scale))
    w = int(img.shape[-1] * int(args.scale))
    scale = h / img.shape[-2]
    coord = make_coord((h, w), flatten=False).cuda()
    cell = torch.ones(1,2).cuda()
    cell[:, 0] *= 2 / h
    cell[:, 1] *= 2 / w
    
    cell_factor = max(scale/scale_max, 1)
    #pred = batched_predict(model, ((img - 0.5) / 0.5).cuda().unsqueeze(0),
    #    coord.unsqueeze(0), cell_factor*cell, bsize=300).squeeze(0)
    pred = model(((img - 0.5) / 0.5).cuda().unsqueeze(0),coord.unsqueeze(0), cell_factor*cell).squeeze(0)
    pred = (pred * 0.5 + 0.5).clamp(0, 1).reshape(3, h, w).cpu()
    #pred_final = np.transpose(pred, (1, 2, 0))
    img_pred = np.array(transforms.ToPILImage()(pred)).astype(np.uint16)
    print(img_pred.shape)
    driver = gdal.GetDriverByName('GTiff')
    output_ds = driver.Create('pred_311.tif', 300, 300, 3, gdal.GDT_UInt16)
    output_ds.SetProjection(low_projection)
    output_ds.SetGeoTransform(low_geo_transform)
    for i in range(3):
        output_ds.GetRasterBand(i + 1).WriteArray(img_pred[:, :, i])
