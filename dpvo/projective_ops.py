import numpy as np
import torch

from .lietorch import SE3, Sim3

MIN_DEPTH = 0.2

def extract_intrinsics(intrinsics):
    return intrinsics[...,None,None,:].unbind(dim=-1)

def coords_grid(ht, wd, **kwargs):
    y, x = torch.meshgrid(
        torch.arange(ht).to(**kwargs).float(),
        torch.arange(wd).to(**kwargs).float())

    return torch.stack([x, y], dim=-1)


def iproj(patches, intrinsics):
    """ inverse projection """
    x, y, d = patches.unbind(dim=2)
    fx, fy, cx, cy = intrinsics[...,None,None].unbind(dim=2)

    lon = (x - cx) / fx
    lat = (y - cy) / fy

    # unit ray and inverse range
    xn = torch.cos(lat) * torch.sin(lon)
    yn = torch.sin(lat)
    zn = torch.cos(lat) * torch.cos(lon)

    X = torch.stack([xn, yn, zn, d], dim=-1)
    return X


def proj(X, intrinsics, depth=False):
    """ projection """

    X, Y, Z, W = X.unbind(dim=-1)
    fx, fy, cx, cy = intrinsics[...,None,None].unbind(dim=2)

    d = 1.0 / torch.sqrt(X**2 + Y**2 + Z**2).clamp(min=0.1)
    x = fx * torch.atan2(X, Z) + cx
    y = fy * torch.atan2(Y, torch.sqrt(X**2 + Z**2)) + cy

    if depth:
        return torch.stack([x, y, d], dim=-1)

    return torch.stack([x, y], dim=-1)


def transform(poses, patches, intrinsics, ii, jj, kk, depth=False, valid=False, jacobian=False, tonly=False):
    """ projective transform """

    # backproject
    X0 = iproj(patches[:,kk], intrinsics[:,ii])

    # transform
    Gij = poses[:, jj] * poses[:, ii].inv()

    if tonly:
        Gij[...,3:] = torch.as_tensor([0,0,0,1], device=Gij.device)

    X1 = Gij[:,:,None,None] * X0

    # project
    x1 = proj(X1, intrinsics[:,jj], depth)


    if jacobian:
        p = X1.shape[2]
        X, Y, Z, H = X1[...,p//2,p//2,:].unbind(dim=-1)
        o = torch.zeros_like(H)
        i = torch.zeros_like(H)

        fx, fy, cx, cy = intrinsics[:,jj].unbind(dim=-1)

        r = torch.sqrt(X**2 + Y**2 + Z**2)
        s = torch.sqrt(X**2 + Z**2).clamp(min=1e-6)
        r2, s2 = r.clamp(min=MIN_DEPTH)**2, s**2

        if isinstance(Gij, SE3):
            Ja = torch.stack([
                H,  o,  o,  o,  Z, -Y,
                o,  H,  o, -Z,  o,  X,
                o,  o,  H,  Y, -X,  o,
                o,  o,  o,  o,  o,  o,
            ], dim=-1).view(1, len(ii), 4, 6)

        elif isinstance(Gij, Sim3):
            Ja = torch.stack([
                H,  o,  o,  o,  Z, -Y,  X,
                o,  H,  o, -Z,  o,  X,  Y,
                o,  o,  H,  Y, -X,  o,  Z,
                o,  o,  o,  o,  o,  o,  o,
            ], dim=-1).view(1, len(ii), 4, 7)
        
        Jp = torch.stack([
                fx*Z/s2,        o,      -fx*X/s2,  o,
            -fy*X*Y/(r2*s),  fy*s/r2, -fy*Y*Z/(r2*s),  o,
        ], dim=-1).view(1, len(ii), 2, 4)

        Jj = torch.matmul(Jp, Ja)
        Ji = -Gij[:,:,None].adjT(Jj)
        
        Jz = torch.matmul(Jp, Gij.matrix()[...,:,3:])

        return x1, (r > MIN_DEPTH).float(), (Ji, Jj, Jz)

    if valid:
        return x1, (X1[...,:3].norm(dim=-1) > MIN_DEPTH).float()
        
    return x1

def point_cloud(poses, patches, intrinsics, ix):
    """ generate point cloud from patches """
    return poses[:,ix,None,None].inv() * iproj(patches, intrinsics[:,ix])


def wrap(delta, intrinsics):
    """ wrap horizontal displacements across the image seam """
    period = 2 * np.pi * intrinsics[...,0].view(1, -1, 1, 1)
    dx, dy = delta.unbind(dim=-1)
    return torch.stack([dx - period * torch.round(dx / period), dy], dim=-1)


def flow_mag(poses, patches, intrinsics, ii, jj, kk, beta=0.3):
    """ projective transform """

    coords0 = transform(poses, patches, intrinsics, ii, ii, kk)
    coords1, val = transform(poses, patches, intrinsics, ii, jj, kk, tonly=False, valid=True)
    coords2 = transform(poses, patches, intrinsics, ii, jj, kk, tonly=True)

    flow1 = wrap(coords1 - coords0, intrinsics[:,jj]).norm(dim=-1)
    flow2 = wrap(coords2 - coords0, intrinsics[:,jj]).norm(dim=-1)

    return beta * flow1 + (1-beta) * flow2, (val > 0.5)
