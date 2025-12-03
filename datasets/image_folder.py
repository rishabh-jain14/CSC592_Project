import os
import json
from PIL import Image

import numpy as np
from torch.utils.data import Dataset
from torchvision import transforms

from datasets import register

@register('image-folder')
class ImageFolder(Dataset):

    def __init__(self, root_path, split_file=None, split_key=None, first_k=None,
                 repeat=1):
        self.repeat = repeat

        if split_file is None:
            filenames = sorted(os.listdir(root_path))
        else:
            with open(split_file, 'r') as f:
                filenames = json.load(f)[split_key]
        if first_k is not None:
            filenames = filenames[:first_k]

        self.files = []
        for filename in filenames:
            file = os.path.join(root_path, filename)
            try:
              test = np.load(file, allow_pickle=True)
            except:
              print(filename)
            if(test.shape[0] == 480 and test.shape[1] == 480 and test.shape[2] == 3):
                img_ds1 = []
                for x in range(0, test.shape[-1]):
                    img_ds1.append(test[:, :, x])
                img1 = (np.array(img_ds1)).astype(np.float32)
                img1 = img1.astype(np.float32)
                self.files.append(transforms.ToTensor()(img1))
            else:
                continue
            #ds = test.item()
            #img1 = ds['wv2']
            #img2 = ds['wv1']
            #img_ds1 = []
            #for x in range(0, img1.shape[-1]):
            #    img_ds1.append(img1[:, :, x])
            #img1 = (np.array(img_ds1)).astype(np.float32)
            #img1 = img1.astype(np.float32)
            #img_ds2 = []
            #for x in range(0, img2.shape[-1]):
            #    img_ds2.append(img2[:, :, x])
            #img2 = (np.array(img_ds2)).astype(np.float32)
            #### img2 = img2.astype(np.float32)
            #self.files.append(transforms.ToTensor()(img1))
            #self.files.append(transforms.ToTensor()(img2))

    def __len__(self):
        return len(self.files) * self.repeat

    def __getitem__(self, idx):
        x = self.files[idx % len(self.files)]
        return x