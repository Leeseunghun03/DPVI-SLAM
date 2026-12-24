# The spherical convolution is adapted from 360DVO (https://github.com/chris1004336379/360DVO),
# Copyright (c) 2026, MIT License. See THIRD_PARTY_LICENSES.
# Its sampling pattern follows SphereNet (Coors et al., ECCV 2018).

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def sphere_grid(ht, wd, kernel_size, stride):
    """ Tangent-plane kernel locations on an equirectangular image, (1, H*Kh, W*Kw, 2) in [-1, 1] """
    kh, kw = kernel_size
    dlat, dlon = np.pi / ht, 2 * np.pi / wd

    ry = np.arange(kh) - kh // 2
    rx = np.arange(kw) - kw // 2
    kx, ky = np.meshgrid(np.tan(rx * dlon), np.tan(ry * dlat) / np.cos(ry * dlon))
    rho = np.sqrt(kx**2 + ky**2)
    rho[kh // 2, kw // 2] = 1e-8
    nu = np.arctan(rho)

    lat0 = (np.arange(0, ht, stride[0]) / ht - 0.5)[:, None, None] * np.pi
    lon0 = (np.arange(0, wd, stride[1]) / wd - 0.5) * 2 * np.pi

    # inverse gnomonic projection, one row of kernels per latitude
    lat = np.arcsin(np.cos(nu) * np.sin(lat0) + ky * np.sin(nu) * np.cos(lat0) / rho)
    lon = np.arctan(kx * np.sin(nu) / (rho * np.cos(lat0) * np.cos(nu) - ky * np.sin(lat0) * np.sin(nu)))

    H, W = len(lat0), len(lon0)
    grid = np.empty((H, kh, W, kw, 2), dtype=np.float32)
    for i in range(H):
        x = (lon[i, :, None] + lon0[:, None]) / (2 * np.pi) + 0.5
        grid[i, ..., 0] = 2 * (x * wd % wd) / wd - 1
        grid[i, ..., 1] = 2 * lat[i, :, None] / np.pi
    return torch.from_numpy(grid).view(1, H*kh, W*kw, 2)


class SphereConv2d(nn.Conv2d):
    """ Convolution on the tangent planes of an equirectangular image """

    grids = {}  # shared by the encoders

    def forward(self, x):
        b, _, ht, wd = x.shape
        key = (ht, wd, self.kernel_size, self.stride, x.device)
        if key not in self.grids:
            self.grids[key] = sphere_grid(ht, wd, self.kernel_size, self.stride).to(x.device)

        grid = self.grids[key].expand(b, -1, -1, -1)
        x = F.grid_sample(x, grid, mode='nearest', align_corners=True)
        return F.conv2d(x, self.weight, self.bias, stride=self.kernel_size)
