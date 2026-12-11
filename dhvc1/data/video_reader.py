import numpy as np
from PIL import Image
from torchvision.transforms import ToTensor

class Reader:
    def __init__(self, files, width, height):
        self._format = Format(height, width)
        self._files = files
        self._length = len(files)
        self._tf = ToTensor()
        self._device = 'cpu'

    def __len__(self):
        return self._length
    
    def __iter__(self):
        for i in range(self._length):
            yield self.read(i)

    def set_device(self, device):
        self._device = device

    def read(self, index):
        file = self._files[index]
        frame = np.asarray(Image.open(file).convert("RGB")).copy()
        frame = self._tf(frame).unsqueeze(0)
        frame = frame.to(self._device)
        return frame
    
    def read_until(self, index):
        if index == -1:
            index = self._length
        return [self.read(i) for i in range(index)]


class Format:
    def __init__(self, h, w):
        self._height = h
        self._width = w