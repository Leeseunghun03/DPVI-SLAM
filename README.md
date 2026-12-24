# 360 DPVI-SLAM

> Monocular 360° visual-inertial SLAM with deep patch tracking and loop closure

Code for **360DVIO: Deep Visual-Inertial Odometry Using a 360-Degree Camera** ([ICCAS 2026](https://doi.org/10.23919/ICCAS71419.2026.11813980)), reimplemented on [DPVI-SLAM](https://github.com/Leeseunghun03/DPVI-SLAM/tree/main) with loop closure added.

## Installation

Tested on Ubuntu 22.04 with Python 3.11, PyTorch 2.3.1 and CUDA 11.8.

```bash
git clone --recursive -b 360ver https://github.com/Leeseunghun03/DPVI-SLAM.git
cd DPVI-SLAM
conda env create -f environment.yml
conda activate dpvi

wget https://gitlab.com/libeigen/eigen/-/archive/3.4.0/eigen-3.4.0.zip
unzip eigen-3.4.0.zip -d thirdparty

pip install --no-build-isolation .
```

GTSAM is modified to extend its Python wrapper, so install it from `thirdparty/gtsam`:

```bash
cd thirdparty/gtsam
mkdir build && cd build
cmake .. -DGTSAM_BUILD_PYTHON=ON -DGTSAM_PYTHON_VERSION=3.11 \
    -DGTSAM_BUILD_TESTS=OFF -DGTSAM_BUILD_EXAMPLES_ALWAYS=OFF \
    -DCMAKE_INSTALL_PREFIX=$CONDA_PREFIX
make -j4
make install
make python-install
cd ../../..
```

Download the 360DVO weights ([Google Drive](https://drive.google.com/file/d/17x0V5DnXye5f1qlWLK80yRG6luInPmid/view?usp=sharing)) and place `360dvo.pth` in the repository root.

### Classic loop closure (optional)

Requires the OpenCV C++ library (`libopencv-dev` on Ubuntu).

```bash
cd DBoW2
mkdir build && cd build
cmake .. -DCMAKE_INSTALL_PREFIX=$CONDA_PREFIX
make -j4
make install
cd ../..

pip install ./DPRetrieval
```

ORB vocabulary from [ORB-SLAM3](https://github.com/UZ-SLAMLab/ORB_SLAM3):

```bash
wget https://github.com/UZ-SLAMLab/ORB_SLAM3/raw/master/Vocabulary/ORBvoc.txt.tar.gz
tar -xzf ORBvoc.txt.tar.gz
```

### Viewer (optional)

Pangolin needs the packages listed in `Pangolin/scripts/install_prerequisites.sh`.

```bash
cd Pangolin
mkdir build && cd build
cmake .. -DBUILD_PANGOLIN_PYTHON=OFF -DCMAKE_INSTALL_PREFIX=$CONDA_PREFIX
make -j4
make install
cd ../..

pip install --no-build-isolation ./DPViewer
```

Pass `--viz` to open the viewer.

## Hilti

Sequences of the [Hilti-Trimble SLAM Challenge 2026](https://github.com/Hilti-Research/hilti-trimble-slam-challenge-2026), with the two fisheye images stitched into a panorama in the `cam0` frame:

```
<hiltidir>/<scene>_pano/images/*.jpg
<hiltidir>/<scene>_pano/cam_timestamps.txt    # one timestamp per image [s]
<hiltidir>/<scene>_pano/imu_data.csv          # timestamp,ax,ay,az,gx,gy,gz
<gtdir>/<scene>.txt                           # TUM format, cam0 to map
```

```bash
python evaluate_hilti.py --hiltidir <hiltidir> --gtdir <gtdir> --scenes floor_1_2025-05-05_run_1 --plot --save_trajectory
```

Use `--opts LOOP_CLOSURE False CLASSIC_LOOP_CLOSURE False` for visual-inertial odometry only, or `--opts ENABLE_IMU False` for monocular 360 DPV-SLAM.

For a video or a directory of panoramas without IMU:

```bash
python demo.py --imagedir <path> --plot
```

## Other datasets

Copy `config/hilti.yaml` and set

| Key | |
|---|---|
| `T_BC` | camera-to-body (IMU) transform, row-major 4x4 |
| `TIME_OFFSET` | IMU time minus camera time |
| `ACC_NOISE`, `GYR_NOISE` | white noise densities |
| `ACC_BIAS_NOISE`, `GYR_BIAS_NOISE` | bias random walk densities |
| `GRAVITY` | local gravity magnitude |

Images must be full 360° x 180° equirectangular panoramas, with H and W multiples of 16. The camera frame is x right, y down and z towards the image center. Timestamps are in seconds.

```python
import torch
from dpvo.config import cfg
from dpvo.dpvo import DPVO
from dpvo.stream import erp_intrinsics

cfg.merge_from_file("config/my_dataset.yaml")
slam = DPVO(cfg, "360dvo.pth", ht=H, wd=W)
slam.set_imu(imu)  # (N, 7): t, wx, wy, wz, ax, ay, az  [s, rad/s, m/s^2]
intrinsics = torch.from_numpy(erp_intrinsics(H, W)).cuda()
with torch.no_grad():
    for t, image in stream:  # image: (3, H, W) uint8 BGR CUDA tensor
        slam(t, image, intrinsics)
    poses, tstamps = slam.terminate()
```

## Acknowledgements

The spherical convolution follows [360DVO](https://github.com/chris1004336379/360DVO) and [SphereNet](https://github.com/mty1203/spherenet). The GTSAM extensions in `thirdparty/gtsam` come from [DBA-Fusion](https://github.com/GREAT-WHU/DBA-Fusion) and [DM-VIO](https://github.com/lukasvst/dm-vio).

## References

See the [main branch](https://github.com/Leeseunghun03/DPVI-SLAM/tree/main#references) for DPVO, DPV-SLAM and DEIO.

```bibtex
@inproceedings{lee2026360dvio,
  title={{360DVIO}: Deep Visual-Inertial Odometry Using a 360-Degree Camera},
  author={Lee, Seunghun and Nam, Jihun and Myung, Hyun},
  booktitle={International Conference on Control, Automation and Systems},
  pages={2607--2611},
  year={2026},
  doi={10.23919/ICCAS71419.2026.11813980}
}

@article{guo2026360dvo,
  title={{360DVO}: Deep Visual Odometry for Monocular 360-Degree Camera},
  author={Guo, Xiaopeng and Xu, Yinzhe and Huang, Huajian and Yeung, Sai-Kit},
  journal={IEEE Robotics and Automation Letters},
  volume={11},
  number={3},
  pages={3079--3086},
  year={2026}
}

@inproceedings{coors2018spherenet,
  title={{SphereNet}: Learning Spherical Representations for Detection and Classification in Omnidirectional Images},
  author={Coors, Benjamin and Condurache, Alexandru Paul and Geiger, Andreas},
  booktitle={European Conference on Computer Vision},
  year={2018}
}
```

## License

DPVI-SLAM is released under GPLv3, as it includes GPL code from DBA-Fusion, DM-VIO and evo.
Third-party licenses are listed in [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES).
