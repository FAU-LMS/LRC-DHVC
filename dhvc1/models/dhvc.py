import math
import time
import struct
import models.utils as utils
from collections import OrderedDict

import torch
import torch.nn as nn
import torch.nn.functional as tnf

from .common import FeatureExtractor, MyConvNeXtBlock, TemporalLatentBlock, \
    patch_downsample, patch_upsample, myconvnext_down
from .sft import SFT, QMapEncoder
from .preblur import controlled_blur

import matplotlib.pyplot as plt
import numpy as np


class HierarchicalVideoCodec(nn.Module):
    log2_e = math.log2(math.e)

    def __init__(self, config: dict):
        super().__init__()
        # feature extractor (bottom-up path)
        self.encoder = FeatureExtractor(config.pop('enc_blocks'))
        # latent variable blocks (top-down path)
        self.dec_blocks = nn.ModuleList(config.pop('dec_blocks'))

        self.fea_blocks = nn.ModuleList(config.pop('fea_blocks'))
        
        if config['sft']:
            self.sft = True
            self.qmap_encoder = QMapEncoder(config.pop('enc_qmap'))
            self.qmap_decoder = nn.ModuleList(config.pop('dec_qmap'))
        else:
            self.sft = False
            self.qmap_decoder = nn.ModuleList([nn.Identity() for _ in range(len(self.dec_blocks))])
        

        width = self.dec_blocks[0].in_channels
        self.bias = nn.Parameter(torch.zeros(1, width, 1, 1))

        self.bias_list = []
        for z_dim, z_num in zip(config['z_dims'], config['z_nums']):
            for _ in range(z_num):
                bias = nn.Parameter(torch.zeros(1, z_dim, 1, 1))
                self.bias_list.append(bias)
        self.bias_list = nn.ParameterList(self.bias_list)
        self.z_nums = config['z_nums']

        self.compressing = False
        self.alpha = config['loss']['alpha']
        self.beta = config['loss']['beta']
        self.gamma = config['loss']['gamma']
        self.blur_strength = config['blur_strength']

    def get_bias(self, bhw_repeat=(1,1,1)):
        nB, nH, nW = bhw_repeat
        feature = self.bias.expand(nB, -1, nH, nW)
        return feature
    
    def get_temp_bias(self, frame):
        nB, _, nH, nW = frame.shape
        nH, nW = nH//64, nW//64
        z_list = []
        i = 0
        for z_num in self.z_nums:
            for _ in range(z_num):
                z = self.bias_list[i].expand(nB, -1, nH, nW)
                z_list.append(z)
                i += 1
            nH, nW = nH*2, nW*2
        return z_list

    def mse_loss(self, fake, real):
        assert fake.shape == real.shape
        return tnf.mse_loss(fake, real, reduction='none').mean(dim=(1,2,3))
    
    def _get_distortion(self, fake, real, qmap):
        lmbda = torch.clamp(self.alpha * torch.exp(self.beta*qmap) - self.gamma, min=0)
        return 255**2 * (lmbda * tnf.mse_loss(fake, real, reduction='none')).mean(dim=(1,2,3))

    def forward(self, frames, qmaps):
        # initialize statistics for training and logging
        if self.blur_strength > 0:
            blurred_frames = []
            for frame, qmap in zip(frames, qmaps):
                blurred_frame = controlled_blur(frame, qmap, max_sigma=self.blur_strength)
                blurred_frames.append(blurred_frame)
            frames = blurred_frames
        stats = OrderedDict()
        stats_keys = ['loss', 'bpp', 'psnr']
        for key in stats_keys:
            stats[key] = 0.0
        x_hats = []

        z_list = self.get_temp_bias(frames[0])
        z_lists = [z_list, z_list]

        for i, (frame, qmap) in enumerate(zip(frames, qmaps)):
            frame_stats = self.forward_frame(frame, qmap, z_lists, get_latent=True, return_rec=True)
            z_lists = [z_lists[-1], frame_stats['z']]

            # logging
            stats['loss'] = stats['loss'] + frame_stats['loss']
            stats['bpp']  = stats['bpp'] + frame_stats['bpp']
            stats['psnr']    += float(frame_stats['psnr'])
            stats['max_loss_idx'] = int(frame_stats['max_loss_idx'])
            x_hats.append(frame_stats['im_hat'])
            #kl_image = frame_stats['kl_tensor'].numpy()
            #kl_image = kl_image / kl_image.max()
            #plt.imsave(f"heatmap_{i}.png", kl_image[0, 0], cmap="magma")
            #img = np.clip(frame_stats['im_hat'][0].cpu().numpy().transpose(1, 2, 0), 0, 1)
            #plt.imsave(f"frame_{i}.png", img)
            #pdg_image = frame_stats['pdg'].numpy()
            #plt.imsave(f"pdg_{i}.png", pdg_image[0, 0], cmap="gray")

        # average over p-frames only
        for key in stats_keys:
            stats[key] = stats[key] / len(frames)
        stats['x_hats'] = x_hats

        return stats

    def forward_frame(self, x, qmap, z_lists, get_latent=False, return_rec=False):
        _, _, imH, imW = x.shape
        if self.sft:
            cond_enc = self.qmap_encoder(torch.cat([x, qmap], dim=1))
            enc_features = self.encoder(x, cond_enc)
        else:
            enc_features = self.encoder(torch.cat([x, qmap], dim=1))
        stats_all = []
        z_new_list = []
        nB, _, nH, nW = enc_features[min(enc_features.keys())].shape
        feature = self.get_bias(bhw_repeat=(nB, nH, nW))
        dec_feature = None
        i = 0
        #kl_tensor = torch.zeros((1, 1, imH, imW))
        #pdg_list = []
        for _, (block, fea_block, qmap_block) in enumerate(zip(self.dec_blocks, self.fea_blocks, self.qmap_decoder)):
            if getattr(block, 'is_latent_block', False):
                key = int(feature.shape[2])
                f_enc = enc_features[key]
                f_ctx = [z_list[i] for z_list in z_lists]
                feature, dec_feature, stats = block(feature, dec_feature, f_ctx, enc_feature=f_enc, mode='trainval',
                                                        get_latent=get_latent)
                #kl_block = stats['kl'].clone().cpu()
                #repeats = imH // kl_block.shape[-2]
                #kl_block = torch.repeat_interleave(torch.repeat_interleave(kl_block, repeats, dim=-1), repeats, dim=-2).sum(dim=1, keepdim=True)
                #kl_tensor += kl_block
                if get_latent:
                    z_new_list.append(stats['z'])#.detach())
                    #pdg = stats['pdg'].clone().cpu().detach()
                    #repeats = imH // pdg.shape[-2]
                    #pdg = torch.repeat_interleave(torch.repeat_interleave(pdg, repeats, dim=-1), repeats, dim=-2)
                    #pdg_list.append(pdg)
                stats_all.append(stats)
                i += 1
            elif getattr(block, 'is_sft_block', False):
                dec_feature = block(dec_feature, cond_dec)
            else:
                dec_feature = block(dec_feature)
            feature = fea_block(feature)
            cond_dec = qmap_block(feature)
        x_hat = dec_feature

        # ================ Compute Loss ================
        # rate
        kl_divergences = [stat['kl'].sum(dim=(1, 2, 3)) for stat in stats_all]
        ndims = float(imH * imW)
        kl = self.log2_e * sum(kl_divergences) / ndims # nats per dimension
        # distortion
        distortion = self.mse_loss(x_hat, x)
        # rate + distortion
        loss = kl + self._get_distortion(x_hat, x, qmap)
        max_loss_idx = loss.argmax()
        loss = loss.mean(0)

        stats = OrderedDict()
        stats['loss'] = loss#.detach()
        stats['bpp'] = kl.mean(0)#.detach()
        stats['mse'] = distortion.mean(0)#.detach()
        stats['max_loss_idx'] = max_loss_idx.item()

        # ================ Logging ================
        with torch.no_grad():
            # for training print
            x_hat = x_hat#.detach()
            im_mse = tnf.mse_loss(x_hat, x, reduction='mean')
            psnr = -10 * math.log10(im_mse.item())
            stats['psnr'] = psnr

        if get_latent:
            stats['z'] = z_new_list
        if return_rec:
            stats['im_hat'] = x_hat#.detach()
            #stats['kl_tensor'] = kl_tensor.detach()
            #stats['pdg'] = torch.mean(torch.stack(pdg_list, dim=1), dim=1)
        return stats

    def compress_mode(self, mode=True):
        if mode:
            for block in self.dec_blocks:
                if hasattr(block, 'update'):
                    block.update()
        self.compressing = mode

    @torch.no_grad()
    def compress(self, x, qmap, z_lists, get_latent=False):
        if self.sft:
            cond_enc = self.qmap_encoder(torch.cat([x, qmap], dim=1))
            enc_features = self.encoder(x, cond_enc)
        else:
            enc_features = self.encoder(torch.cat([x, qmap], dim=1))

        nB, _, nH, nW = enc_features[min(enc_features.keys())].shape
        feature = self.get_bias(bhw_repeat=(nB, nH, nW))
        strings_all = []
        head_info = struct.pack('3H', nB, nH, nW)
        dec_feature = None
        i = 0
        for _, (block, fea_block, qmap_block) in enumerate(zip(self.dec_blocks, self.fea_blocks, self.qmap_decoder)):
            if getattr(block, 'is_latent_block', False):
                key = int(feature.shape[2])
                f_enc = enc_features[key]
                f_ctx = [z_list[i] for z_list in z_lists]
                feature, dec_feature, stats = block(feature, dec_feature, f_ctx, enc_feature=f_enc, mode='compress',
                                                    get_latent=get_latent)
                strings_all.extend(stats['strings'])
                i += 1
            elif getattr(block, 'is_sft_block', False):
                dec_feature = block(dec_feature, cond_dec)
            else:
                dec_feature = block(dec_feature)
            feature = fea_block(feature)
            cond_dec = qmap_block(feature)
        strings_all = utils.pack_byte_strings(strings_all)
        return head_info, strings_all

    @torch.no_grad()
    def decompress(self, head_info, compressed_object, z_lists, num_latents=5, get_latent=False):
        nB, nH, nW = struct.unpack('3H', head_info) # smallest feature shape
        compressed_object = utils.unpack_byte_string(compressed_object)
        compressed_object = [[s,] for s in compressed_object]
        z_new_list = []
        feature = self.get_bias(bhw_repeat=(nB, nH, nW))
        dec_feature = None
        str_i = 0
        i = 0
        for _, (block, fea_block, qmap_block) in enumerate(zip(self.dec_blocks, self.fea_blocks, self.qmap_decoder)):
            if getattr(block, 'is_latent_block', False):
                strs_batch = compressed_object[str_i]
                f_ctx = [z_list[i] for z_list in z_lists]
                feature, dec_feature, stats = block(feature, dec_feature, f_ctx, mode='decompress',
                                                        strings=strs_batch, get_latent=get_latent)

                if get_latent:
                    z_new_list.append(stats['z'])
                str_i += 1
                i += 1
            elif getattr(block, 'is_sft_block', False):
                dec_feature = block(dec_feature, cond_dec)
            else:
                dec_feature = block(dec_feature)
            feature = fea_block(feature)
            cond_dec = qmap_block(feature)
        x_hat = dec_feature
        if get_latent:
            return x_hat, z_new_list
        return x_hat
    

def dhvc_base(sft=False, loss_dict=False, blur_strength=0.0):
    cfg = dict()

    ch = 128
    enc_dims = [192, ch*3, ch*4, ch*4, ch*4]
    dec_dims = [ch*4, ch*4, ch*3, ch*2, ch*1]
    z_dims = [32, 32, 96, 8]

    im_channels = 3
    cfg['enc_blocks'] = [
        # 64x64
        patch_downsample(im_channels if sft else im_channels+1, enc_dims[0], rate=4),
        # 16x16
        *[MyConvNeXtBlock(enc_dims[0], kernel_size=7) for _ in range(6)],
        SFT(enc_dims[0], 64) if sft else nn.Identity(),
        myconvnext_down(enc_dims[0], enc_dims[1]),
        # 8x8
        *[MyConvNeXtBlock(enc_dims[1], kernel_size=7) for _ in range(2)],
        SFT(enc_dims[1], 64) if sft else nn.Identity(),
        myconvnext_down(enc_dims[1], enc_dims[2]),
        # 4x4
        *[MyConvNeXtBlock(enc_dims[2], kernel_size=5) for _ in range(2)],
        SFT(enc_dims[2], 64) if sft else nn.Identity(),
        myconvnext_down(enc_dims[2], enc_dims[3]),
        # 2x2
        *[MyConvNeXtBlock(enc_dims[3], kernel_size=3) for _ in range(4)],
        SFT(enc_dims[3], 64) if sft else nn.Identity(),
        myconvnext_down(enc_dims[3], enc_dims[4]),
        # 1x1
        *[MyConvNeXtBlock(enc_dims[4], kernel_size=1) for _ in range(4)],
        SFT(enc_dims[4], 64) if sft else nn.Identity()
    ]
    
    cfg['enc_qmap'] = [
        # 64x64
        patch_downsample(4, 64, 4),
        # 16x16
        *[MyConvNeXtBlock(64, kernel_size=7) if i < 2 else nn.Identity() for i in range(6)],
        nn.Identity(),
        myconvnext_down(64, 64),
        # 8x8
        *[MyConvNeXtBlock(64, kernel_size=7) for _ in range(2)],
        nn.Identity(),
        myconvnext_down(64, 64),
        # 4x4
        *[MyConvNeXtBlock(64, kernel_size=5) for _ in range(2)],
        nn.Identity(),
        myconvnext_down(64, 64),
        # 2x2
        *[MyConvNeXtBlock(64, kernel_size=3) if i < 2 else nn.Identity() for i in range(4)],
        nn.Identity(),
        myconvnext_down(64, 64),
        # 1x1
        *[MyConvNeXtBlock(64, kernel_size=1) if i < 2 else nn.Identity() for i in range(4)],
        nn.Identity()
    ]

    cfg['dec_blocks'] = [
        # 1x1
        *[TemporalLatentBlock(dec_dims[0], z_dims[0], enc_width=enc_dims[-1], kernel_size=1, mlp_ratio=4) for _ in range(1)],
        MyConvNeXtBlock(dec_dims[0], kernel_size=1, mlp_ratio=4),
        SFT(dec_dims[0], 64) if sft else nn.Identity(),
        patch_upsample(dec_dims[0], dec_dims[1], rate=2),
        # 2x2
        MyConvNeXtBlock(dec_dims[1], kernel_size=3, mlp_ratio=3),
        *[TemporalLatentBlock(dec_dims[1], z_dims[1], enc_width=enc_dims[-2], kernel_size=3, mlp_ratio=3) for _ in range(2)],
        MyConvNeXtBlock(dec_dims[1], kernel_size=3, mlp_ratio=3),
        SFT(dec_dims[1], 64) if sft else nn.Identity(),
        patch_upsample(dec_dims[1], dec_dims[2], rate=2),
        # 4x4
        MyConvNeXtBlock(dec_dims[2], kernel_size=5, mlp_ratio=2),
        *[TemporalLatentBlock(dec_dims[2], z_dims[2], enc_width=enc_dims[-3], kernel_size=5, mlp_ratio=2) for _ in range(1)],
        MyConvNeXtBlock(dec_dims[2], kernel_size=5, mlp_ratio=2),
        SFT(dec_dims[2], 64) if sft else nn.Identity(),
        patch_upsample(dec_dims[2], dec_dims[3], rate=2),
        # 8x8
        MyConvNeXtBlock(dec_dims[3], kernel_size=7, mlp_ratio=1.75),
        *[TemporalLatentBlock(dec_dims[3], z_dims[3], enc_width=enc_dims[-4], kernel_size=7, mlp_ratio=1.75) for _ in range(1)],
        MyConvNeXtBlock(dec_dims[3], kernel_size=7, mlp_ratio=1.75),
        SFT(dec_dims[3], 64) if sft else nn.Identity(),
        patch_upsample(dec_dims[3], dec_dims[4], rate=2),
        # 16x16
        *[MyConvNeXtBlock(dec_dims[4], kernel_size=7, mlp_ratio=1.5) for _ in range(8)],
        SFT(dec_dims[4], 64) if sft else nn.Identity(),
        patch_upsample(dec_dims[4], im_channels, rate=4)
    ]

    cfg['fea_blocks'] = [
        # 1x1
        *[nn.Identity() for _ in range(1)],
        MyConvNeXtBlock(dec_dims[0], kernel_size=1, mlp_ratio=4),
        nn.Identity(),
        patch_upsample(dec_dims[0], dec_dims[1], rate=2),
        # 2x2
        MyConvNeXtBlock(dec_dims[1], kernel_size=3, mlp_ratio=3),
        *[nn.Identity() for _ in range(2)],
        MyConvNeXtBlock(dec_dims[1], kernel_size=3, mlp_ratio=3),
        nn.Identity(),
        patch_upsample(dec_dims[1], dec_dims[2], rate=2),
        # 4x4
        MyConvNeXtBlock(dec_dims[2], kernel_size=5, mlp_ratio=2),
        *[nn.Identity() for _ in range(1)],
        MyConvNeXtBlock(dec_dims[2], kernel_size=5, mlp_ratio=2),
        nn.Identity(),
        patch_upsample(dec_dims[2], dec_dims[3], rate=2),
        # 8x8
        MyConvNeXtBlock(dec_dims[3], kernel_size=7, mlp_ratio=1.75),
        *[nn.Identity() for _ in range(1)],
        MyConvNeXtBlock(dec_dims[3], kernel_size=7, mlp_ratio=1.75),
        nn.Identity(),
        patch_upsample(dec_dims[3], dec_dims[4], rate=2),
        # 16x16
        *[MyConvNeXtBlock(dec_dims[4], kernel_size=7, mlp_ratio=1.5) for _ in range(8)],
        nn.Identity(),
        patch_upsample(dec_dims[4], im_channels, rate=4)
    ]
    
    cfg['dec_qmap'] = [
        # 1x1
        *[nn.Identity() for _ in range(1)],
        MyConvNeXtBlock(dec_dims[0], 64, kernel_size=1, residual=False),
        *[nn.Identity() for _ in range(5)],
        MyConvNeXtBlock(dec_dims[1], 64, kernel_size=3, residual=False),
        *[nn.Identity() for _ in range(4)],
        MyConvNeXtBlock(dec_dims[2], 64, kernel_size=5, residual=False),
        *[nn.Identity() for _ in range(4)],
        MyConvNeXtBlock(dec_dims[3], 64, kernel_size=7, residual=False),
        *[nn.Identity() for _ in range(9)],
        MyConvNeXtBlock(dec_dims[4], 64, kernel_size=7, residual=False),
        *[nn.Identity() for _ in range(2)], 
    ]

    cfg['z_dims'] = dec_dims
    cfg['z_nums'] = [1, 2, 1, 1]
    cfg['sft'] = sft
    
    if loss_dict:
        print("Used loss dict")
        cfg['loss'] = loss_dict
    else:
        print("Loss dict not used!")
        cfg['loss'] = {
            'alpha': 0.001,
            'beta': 6,
            'gamma': 0,
        }
    cfg['blur_strength'] = blur_strength
    model = HierarchicalVideoCodec(cfg)
    return model


if __name__ == "__main__":
    model = dhvc_base()
    im = torch.ones([1, 3, 64, 64])
    frames = []
    frames.append(im)
    frames.append(im)
    frames.append(im)
    qmap = torch.ones([1, 1, 64, 64])
    qmaps = []
    qmaps.append(qmap)
    qmaps.append(qmap)
    qmaps.append(qmap)
    out = model(frames, qmaps)



