import random
import numpy as np 
import cv2

import torch

class QMapGenerator:
    def __init__(self, config: dict):
        self.fading_prob = config['fading_prob']
        self.fading_diff_min = config['fading_diff'][0]
        self.fading_diff_max = config['fading_diff'][1]
        self.objects_min = config['num_objects'][0]
        self.objects_max = config['num_objects'][1]
        self.objects_size_min = config['objects_size'][0]
        self.objects_size_max = config['objects_size'][1]
        #self.objects_noise_prob = config['objects_noise_prob']
        #self.objects_noise_min = config['objects_noise'][0]
        #self.objects_noise_max = config['objects_noise'][1]
        self.temporal_change = config['temporal_change']
        self.temporal_shift = config['temporal_shift']
        
    def reset(self):
        self.qmap_config = None
        
    def generate_qmap_config(self, H, W):
        if self.qmap_config is None:
            qmap_config = {}
            if random.random() < self.fading_prob:
                qmap_config['fading_dir'] = random.choice(["L", "R", "U", "D"])
                fading_diff = random.uniform(self.fading_diff_min, self.fading_diff_max)
            else:
                qmap_config['fading_dir'] = "N"
                fading_diff = 0
            fading_min = random.uniform(0, 1-fading_diff)
            qmap_config['fading_min'] = fading_min
            qmap_config['fading_max'] = fading_min + fading_diff
            num_objects = random.randint(self.objects_min, self.objects_max)
            qmap_config['num_objects'] = num_objects
            qmap_config['objects'] = {}
            for i in range(num_objects):
                qmap_config['objects'][i] = {}
                shape = random.choice(["Rectangle", "Circle"])
                qmap_config['objects'][i]['shape'] = shape
                qmap_config['objects'][i]['value'] = random.uniform(qmap_config['fading_max'], 1.)
                #if random.random() < self.objects_noise_prob:
                #    qmap_config['objects'][i]['noise'] = random.uniform(self.objects_noise_min, self.objects_noise_max)
                #else:
                #    qmap_config['objects'][i]['noise'] = 0
                height = random.randint(self.objects_size_min, self.objects_size_max)
                if shape != "Circle":
                    width = random.randint(self.objects_size_min, self.objects_size_max)
                else:
                    width = height
                qmap_config['objects'][i]['height'] = height
                qmap_config['objects'][i]['width'] = width
                qmap_config['objects'][i]['x_pos'] = random.randint(-width+1, W)
                qmap_config['objects'][i]['y_pos'] = random.randint(-height+1, H)
        else:
            qmap_config = self.qmap_config
            fading_min = qmap_config['fading_min'] + random.uniform(-self.temporal_change, self.temporal_change)
            if qmap_config['fading_dir'] != 'N':
                fading_max = qmap_config['fading_max'] + random.uniform(-self.temporal_change, self.temporal_change)
                fading_max = max(min(fading_max, fading_min + self.fading_diff_max), fading_min+self.fading_diff_min)
            else:
                fading_max = fading_min
            qmap_config['fading_min'] = fading_min
            qmap_config['fading_max'] = fading_max
            for i in range(qmap_config['num_objects']):
                value = qmap_config['objects'][i]['value'] + random.uniform(-self.temporal_change, self.temporal_change)
                qmap_config['objects'][i]['value'] = max(min(value, 1), 0)
                height = qmap_config['objects'][i]['height'] + random.randint(-self.temporal_shift, self.temporal_shift)
                height = max(min(height, self.objects_size_max), self.objects_size_min)
                if qmap_config['objects'][i]['shape'] != "Circle":
                    width = qmap_config['objects'][i]['width'] + random.randint(-self.temporal_shift, self.temporal_shift)
                    width = max(min(width, self.objects_size_max), self.objects_size_min)
                else:
                    width = height
                x_pos = qmap_config['objects'][i]['x_pos'] + random.randint(-self.temporal_shift, self.temporal_shift)
                y_pos = qmap_config['objects'][i]['y_pos'] + random.randint(-self.temporal_shift, self.temporal_shift)
                x_pos = max(min(x_pos, W), -width+1)
                y_pos = max(min(y_pos, H), -height+1)
                qmap_config['objects'][i]['height'] = height
                qmap_config['objects'][i]['width'] = width
                qmap_config['objects'][i]['x_pos'] = x_pos
                qmap_config['objects'][i]['y_pos'] = y_pos
                
        self.qmap_config = qmap_config
        return qmap_config
    
    def generate_qmap_frame(self, H, W):
        config = self.generate_qmap_config(H, W)
        if config['fading_dir'] == "N":
            qmap = config['fading_min'] * np.ones((H, W))
        elif config['fading_dir'] == "L":
            qmap = np.expand_dims(np.linspace(config['fading_min'], config['fading_max'], W), 1).T.repeat(H, axis=0)
        elif config['fading_dir'] == "R":
            qmap = np.expand_dims(np.linspace(config['fading_max'], config['fading_min'], W), 1).T.repeat(H, axis=0)
        elif config['fading_dir'] == "U":
            qmap = np.expand_dims(np.linspace(config['fading_min'], config['fading_max'], H), 1).repeat(W, axis=1)
        elif config['fading_dir'] == "D":
            qmap = np.expand_dims(np.linspace(config['fading_max'], config['fading_min'], H), 1).repeat(W, axis=1)
        else:
            raise ValueError(f"Unknown fading dir '{config['fading_dir']}'")
        for i in range(config['num_objects']):
            obj = config['objects'][i]
            if obj['shape'] == "Rectangle":
                cv2.rectangle(qmap, (obj['y_pos'], obj['x_pos']), (obj['y_pos']+obj['height'], obj['x_pos']+obj['width']), obj['value'], -1)
            elif obj['shape'] == "Circle":
                cv2.circle(qmap, (obj['y_pos']+obj['height']//2, obj['x_pos']+obj['width']//2), obj['height']//2, obj['value'], -1)
            else:
                raise ValueError(f"Unknown object shape '{obj['shapes']}'")
        qmap = torch.unsqueeze(torch.unsqueeze(torch.from_numpy(qmap), 0), 0)
        return qmap
    
    def generate(self, batch):
        T = len(batch)
        B, _, H, W = batch[0].shape
        qmaps = [torch.empty((B, 1, H, W), dtype=batch[0].dtype, device=batch[0].device) for _ in range(len(batch))]
        for b in range(B):
            self.reset()
            for t in range(T):
                self.generate_qmap_config(H, W)
                qmaps[t][b, :] = self.generate_qmap_frame(H, W)
        return qmaps