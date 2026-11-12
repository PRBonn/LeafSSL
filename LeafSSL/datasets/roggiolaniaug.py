import random
import torch
import yaml
import random
import cv2
import numpy as np
import torchvision.transforms as transforms
from PIL import Image, ImageOps, ImageFilter

class GaussianBlur(object):
    def __init__(self, p):
        self.p = p

    def __call__(self, img):
        if random.random() < self.p:
            sigma = random.random() * 1.9 + 0.1
            return img.filter(ImageFilter.GaussianBlur(sigma))
        else:
            return img


class Solarization(object):
    def __init__(self, p):
        self.p = p

    def __call__(self, img):
        if random.random() < self.p:
            return ImageOps.solarize(img)
        else:
            return img


class Mix(object):

    def __init__(self, p):
        self.p = p 

    def __call__(self, img):
        if random.random() < self.p:
            return img

        x = np.array(img)
        x2 = np.flipud(x)
        x3 = np.fliplr(x)
        for i in range(x.shape[0]):
            for j in range(x.shape[1]):
                r = random.random()
                if r < 0.33:
                    x[i][j] = x2[i][j]
                elif r < 0.66:
                    x[i][j] = x3[i][j]

        return Image.fromarray(x)
 
class RandomErasing:
    def __init__(self, p, area):
        self.p = p
        self.area = area

    def __call__(self, img):
        if np.random.random() < self.p:
            return img

        new_img = np.asarray(img)
        S_e = (np.random.random() * self.area + 0.1) * new_img.shape[0] * new_img.shape[1] # random area
        tot = 0

        while tot < S_e:
            y , x = np.random.randint(0, new_img.shape[0]-2) , np.random.randint(0, new_img.shape[1]-2)
            wy, wx = np.random.randint(1, new_img.shape[0] - y) , np.random.randint(1, new_img.shape[1] - x)

            if wy * wx > S_e*2:
                continue

            tot += wy * wx

            random_patch = np.random.rand(wy,wx,3)*255
            new_img[ y : y + wy , x : x + wx , : ] = random_patch
        
        return Image.fromarray(new_img)

class RandomAffine:
    def __init__(self, p, d, t, scale, s, inter):
        self.p = p
        self.degrees = d
        self.translate = t
        self.scale = scale
        self.shear = s
        self.interpolation = inter

    def __call__(self, img):
        if random.random() < self.p:
            return transforms.RandomAffine(degrees = self.degrees,
                                       translate = self.translate,
                                       scale = self.scale,
                                       shear = self.shear,
                                       interpolation = self.interpolation)(img)
        else:
            return img

RoggiolaniTransform = transforms.Compose([


            transforms.RandomApply(
                [transforms.ColorJitter(brightness=0.4, contrast=0.4,
                                        saturation=0.2, hue=[ 0 , 0.125])],
                p=1.0,
            ),

            Mix(p=0.9),

            GaussianBlur(p=0.9),

            RandomErasing(p=1.0, area = 0.35),                
           
            RandomAffine(p = 0.8,
                         d = 180,
                         t = (0.23,0.25),
                         scale = (0.5, 2),
                         s = (0.25 , 0.75 , 0.25 , 0.75 ),
                         inter = transforms.InterpolationMode.BICUBIC),


            ])

