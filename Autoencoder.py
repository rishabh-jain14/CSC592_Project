import time
from osgeo import gdal
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import subprocess
import numpy as np 
import pandas as pd 
import os
import re
import tensorflow as tf
from PIL import Image
from tensorflow.keras.layers import Input, Dense, Conv2D, MaxPooling2D, Dropout, Conv2DTranspose, UpSampling2D, add
from tensorflow.keras.models import Model
from tensorflow.keras import regularizers
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.python.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
import matplotlib.pyplot as plt
from PIL import Image

# tif1 = 'LC09_L2SP_027029_20230920_20230922_02_T1_SR_B2.tif'
# tif2 = 'LC09_L2SP_027029_20230920_20230922_02_T1_SR_B3.tif'
# tif3 = 'LC09_L2SP_027029_20230920_20230922_02_T1_SR_B4.tif'
# 
# output_file = 'merged_landsat.tif'
# 
# data_ls = gdal.Open(tif1, gdal.GA_ReadOnly)
# 
# if data_ls is None:
#     print("Failed to open the file.")
# else:
#     print("File opened successfully.")
#     
# driver = gdal.GetDriverByName("GTiff")
# 
# data_ls_out = driver.Create(output_file, data_ls.RasterXSize, data_ls.RasterYSize, 3, data_ls.GetRasterBand(1).DataType)
# 
# data_ls_out.SetProjection(data_ls.GetProjection())
# data_ls_out.SetGeoTransform(data_ls.GetGeoTransform())
# data_ls = None
# 
# for i, tif in enumerate([tif1, tif2, tif3]):
#     data_ls_in = gdal.Open(tif, gdal.GA_ReadOnly)
#     band = data_ls_in.GetRasterBand(1)
#     data_ls_out.GetRasterBand(i + 1).WriteArray(band.ReadAsArray())
#     data_ls_in = None
# 
# data_ls_out = None
# 
# merged = gdal.Open("merged_landsat.tif")
# ulx, xres, xskew, uly, yskew, yres  = merged.GetGeoTransform()
# print(merged.GetGeoTransform())
# print(merged.GetProjection())
# ras = merged.GetRasterBand(1)
# data = ras.ReadAsArray()
# 
# 
# merged_ls = 'merged_landsat.tif'
# data = gdal.Open(merged_ls, gdal.GA_ReadOnly)
# 
# band1 = data.GetRasterBand(1).ReadAsArray()
# band2 = data.GetRasterBand(2).ReadAsArray()
# band3 = data.GetRasterBand(3).ReadAsArray()
# 
# band1 = (band1 - band1.min()) * 255.0 / (band1.max() - band1.min())
# band2 = (band2 - band2.min()) * 255.0 / (band2.max() - band2.min())
# band3 = (band3 - band3.min()) * 255.0 / (band3.max() - band3.min())
# 
# rgb_ls = np.dstack((band1, band2, band3)).astype(np.uint16)
# 
# cmd_vrt = "gdalbuildvrt merged_sentinel.vrt -separate T15TVK_20230901T170859_B02_10m.jp2 T15TVK_20230901T170859_B03_10m.jp2 T15TVK_20230901T170859_B04_10m.jp2"
# subprocess.run(cmd_vrt, shell=True)
# cmd_translate = "gdal_translate -of GTiff merged_sentinel.vrt merged_sentinel.tif"
# subprocess.run(cmd_translate, shell=True)
# 
# merged_st = 'merged_sentinel.tif'
# data = gdal.Open(merged_st, gdal.GA_ReadOnly)
# 
# band1 = data.GetRasterBand(1).ReadAsArray()
# band2 = data.GetRasterBand(2).ReadAsArray()
# band3 = data.GetRasterBand(3).ReadAsArray()
# 
# band1 = (band1 - band1.min()) * 255.0 / (band1.max() - band1.min())
# band2 = (band2 - band2.min()) * 255.0 / (band2.max() - band2.min())
# band3 = (band3 - band3.min()) * 255.0 / (band3.max() - band3.min())
# 
# rgb_st = np.dstack((band1, band2, band3)).astype(np.uint8)
# 
# cmd_shape = "gdaltindex clip_sentinel.shp merged_sentinel.tif"
# cmd_warp = "gdalwarp -cutline clip_sentinel.shp -crop_to_cutline merged_landsat.tif clipped_landsat.tif"
# subprocess.run(cmd_shape, shell=True)
# subprocess.run(cmd_warp, shell=True)
# 
# data_clip = gdal.Open('merged_sentinel.tif', gdal.GA_ReadOnly)
# geoTransform = data_clip.GetGeoTransform()
# minx = geoTransform[0]
# maxy = geoTransform[3]
# maxx = minx + geoTransform[1] * data_clip.RasterXSize
# miny = maxy + geoTransform[5] * data_clip.RasterYSize
# subprocess.run('gdal_translate -projwin ' + ' '.join([str(x) for x in [minx, maxy, maxx, miny]]) + ' -of GTiff merged_landsat.tif clipped_landsat_01.tif', shell=True)
# 
# merged_ls_clipped = 'clipped_landsat_01.tif'
# data = gdal.Open(merged_ls_clipped, gdal.GA_ReadOnly)
# 
# band1 = data.GetRasterBand(1).ReadAsArray()
# band2 = data.GetRasterBand(2).ReadAsArray()
# band3 = data.GetRasterBand(3).ReadAsArray()
# 
# band1 = (band1 - band1.min()) * 255.0 / (band1.max() - band1.min())
# band2 = (band2 - band2.min()) * 255.0 / (band2.max() - band2.min())
# band3 = (band3 - band3.min()) * 255.0 / (band3.max() - band3.min())
# 
# rgb_lsc = np.dstack((band1, band2, band3)).astype(np.uint16)
# data = None
# 
# print(rgb_st.shape)
# print(rgb_lsc.shape)
# 
# focus = gdal.Open('clipped_landsat_01.tif', gdal.GA_ReadOnly)
# x_offset = 0
# y_offset = 0
# width = 200
# height = 200
# 
# geo_transform = list(focus.GetGeoTransform())
# geo_transform[0] += x_offset * geo_transform[1]
# geo_transform[3] += y_offset * geo_transform[5]
# output_focus = gdal.GetDriverByName('GTiff').Create('im_focus_ls.tif', width, height, focus.RasterCount, gdal.GDT_UInt16)
# output_focus.SetProjection(focus.GetProjection())
# output_focus.SetGeoTransform(geo_transform)
# for band_num in range(1, 4):
#     band = focus.GetRasterBand(band_num)
#     data = band.ReadAsArray()
#     output_focus.GetRasterBand(band_num).WriteArray(data[x_offset:x_offset+height, y_offset:y_offset+width])
# 
# focus_st = gdal.Open('merged_sentinel.tif', gdal.GA_ReadOnly)
# x_offset = 0
# y_offset = 0
# width = 200*3
# height = 200*3
# 
# geo_transform = list(focus_st.GetGeoTransform())
# geo_transform[0] += x_offset * geo_transform[1]
# geo_transform[3] += y_offset * geo_transform[5]
# output_focus = gdal.GetDriverByName('GTiff').Create('im_focus_st.tif', width, height, focus_st.RasterCount, gdal.GDT_UInt16)
# output_focus.SetProjection(focus_st.GetProjection())
# output_focus.SetGeoTransform(geo_transform)
# for band_num in range(1, 4):
#     band = focus_st.GetRasterBand(band_num)
#     data = band.ReadAsArray()
#     output_focus.GetRasterBand(band_num).WriteArray(data[x_offset:x_offset+height, y_offset:y_offset+width])

# focus_ls = 'im_focus_ls.tif'
# data = gdal.Open(focus_ls, gdal.GA_ReadOnly)
# 
# band1 = data.GetRasterBand(1).ReadAsArray()
# band2 = data.GetRasterBand(2).ReadAsArray()
# band3 = data.GetRasterBand(3).ReadAsArray()
# 
# band1 = (band1 - band1.min()) * 255.0 / (band1.max() - band1.min())
# band2 = (band2 - band2.min()) * 255.0 / (band2.max() - band2.min())
# band3 = (band3 - band3.min()) * 255.0 / (band3.max() - band3.min())
# 
# rgb_fls = np.dstack((band1, band2, band3)).astype(np.uint16)
# data = None
# 
# 
# focus_st = 'im_focus_st.tif'
# data1 = gdal.Open(focus_st, gdal.GA_ReadOnly)
# band1 = data1.GetRasterBand(1).ReadAsArray()
# band2 = data1.GetRasterBand(2).ReadAsArray()
# band3 = data1.GetRasterBand(3).ReadAsArray()
# 
# band1 = (band1 - band1.min()) * 255.0 / (band1.max() - band1.min())
# band2 = (band2 - band2.min()) * 255.0 / (band2.max() - band2.min())
# band3 = (band3 - band3.min()) * 255.0 / (band3.max() - band3.min())
# 
# rgb_fst = np.dstack((band1, band2, band3)).astype(np.uint16)
# data1 = None
# 
# low_res_img = []
# high_res_img = []
# current = 0
# for i in range(rgb_fls.shape[0]-100):
#     for j in range(rgb_fls.shape[0]-100):
#         clip_fls = rgb_fls[i:i+100, j:j+100, :]
#         clip_fst = rgb_fst[3*i:3*i+300, 3*j:3*j+300, :]
#         clip_fls = clip_fls.astype(np.uint8)
#         clip_fst = clip_fst.astype(np.uint8)
#         img_fls = Image.fromarray(clip_fls)
#         img_fst = Image.fromarray(clip_fst)
#         current = current + 1
#         img_fst.save(str(current)+"_fst.png", "PNG")
#         img_fls.save(str(current)+"_fls.png", "PNG")
#         low_res_img.append(str(current)+"_fls.png")
#         high_res_img.append(str(current)+"_fst.png")

low_res_img = []
high_res_img = []
current = 1
for i in range(1, 12000):
    low_res_img.append("img_low_" + str(current)+".png")
    high_res_img.append("img_high_" + str(current)+".png")
    current += 1
img_data = []
img_data.append(low_res_img)
img_data.append(high_res_img)
data2 = pd.DataFrame(img_data)
data2 = data2.T
data2.columns = ['low_res', 'high_res']

batch_size = 4
image_datagen = ImageDataGenerator(rescale=1./255,validation_split=0.15)
mask_datagen = ImageDataGenerator(rescale=1./255,validation_split=0.15)
train_hiresimage_generator = image_datagen.flow_from_dataframe(
        data2,
        x_col='high_res',
        target_size=(300,300),
        class_mode = None,
        batch_size = batch_size,
        seed=42,
        subset='training')

train_lowresimage_generator = image_datagen.flow_from_dataframe(
        data2,
        x_col='low_res',
        target_size=(300,300),
        class_mode = None,
        batch_size = batch_size,
        seed=42,
        subset='training')

val_hiresimage_generator = image_datagen.flow_from_dataframe(
        data2,
        x_col='high_res',
        target_size=(300,300),
        class_mode = None,
        batch_size = batch_size,
        seed=42,
        subset='validation')

val_lowresimage_generator = image_datagen.flow_from_dataframe(
        data2,
        x_col='low_res',
        target_size=(300,300),
        class_mode = None,
        batch_size = batch_size,
        seed=42,
        subset='validation')

train_generator = zip(train_lowresimage_generator, train_hiresimage_generator)
val_generator = zip(val_lowresimage_generator, val_hiresimage_generator)

def imageGenerator(train_generator):
    for (low_res, hi_res) in train_generator:
            yield (low_res, hi_res)

input_img = Input(shape=(300, 300, 3))
l1 = Conv2D(64, (3, 3), padding='same', activation='relu')(input_img)
l2 = Conv2D(64, (3, 3), padding='same', activation='relu')(l1)
l3 = MaxPooling2D(padding='same')(l2)
l3 = Dropout(0.25)(l3)
l4 = Conv2D(128, (3, 3),  padding='same', activation='relu')(l3)
l5 = Conv2D(128, (3, 3), padding='same', activation='relu')(l4)
l6 = MaxPooling2D(padding='same')(l5)
l7 = Conv2D(256, (3, 3), padding='same', activation='relu')(l6)
l8 = UpSampling2D()(l7)
l9 = Conv2D(128, (3, 3), padding='same', activation='relu')(l8)
l10 = Conv2D(128, (3, 3), padding='same', activation='relu')(l9)
l11 = add([l5, l10])
l12 = UpSampling2D()(l11)
l13 = Conv2D(64, (3, 3), padding='same', activation='relu')(l12)
l14 = Conv2D(64, (3, 3), padding='same', activation='relu')(l13)
l15 = add([l14, l2])
decoded = Conv2D(3, (3, 3), padding='same', activation='relu')(l15)
autoencoder = Model(input_img, decoded)
autoencoder.compile(optimizer='adam', loss='mean_squared_error', metrics=['accuracy'])
autoencoder.summary()

train_samples = train_hiresimage_generator.samples
val_samples = val_hiresimage_generator.samples
train_img_gen = imageGenerator(train_generator)
val_image_gen = imageGenerator(val_generator)

checkpoint = ModelCheckpoint("autoencoder.h5", monitor="val_loss", mode="min", save_best_only = True, verbose=1)
earlystop = EarlyStopping(monitor = 'val_loss', min_delta = 0, patience = 9, verbose = 1, restore_best_weights = True)
learning_rate_reduction = ReduceLROnPlateau(monitor='val_loss', patience=5, verbose=1, factor=0.2, min_lr=0.00000001)

hist = autoencoder.fit(train_img_gen,
                    steps_per_epoch=train_samples//batch_size,
                    validation_data=val_image_gen,
                    validation_steps=val_samples//batch_size,
                    epochs=50, callbacks=[earlystop, checkpoint, learning_rate_reduction])

plt.figure(figsize=(20,8))
plt.plot(hist.history['loss'])
plt.plot(hist.history['val_loss'])
plt.title('model loss')
plt.ylabel('loss')
plt.xlabel('epoch')
plt.legend(['train', 'val'], loc='upper left')
output_file = 'model_performance_loss.png'
plt.savefig(output_file, dpi=300, bbox_inches='tight')

n = 1
for i,m in val_generator:
    img,mask = i,m
    sr1 = autoencoder.predict(img)
    if n < 21:
        
        fig, axs = plt.subplots(1 , 3, figsize=(20,4))
        axs[0].imshow(img[0])
        axs[0].set_title('Low Resolution Image')
        axs[1].imshow(mask[0])
        axs[1].set_title('High Resolution Image')
        axs[2].imshow(sr1[0])
        axs[2].set_title('Predicted High Resolution Image')
        output_file = 'out' + str(n) + '.png'
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        n += 1
    else:
        break
        
for image_low in low_res_img:
    pred = autoencoder.predict(image_low)
    output_pred = "output_" + image_low[0:-4] + ".png"
    output_pred_file = Image.fromarray(pred[0])
    output_pred_file.save(output_pred, format = "PNG")


        


