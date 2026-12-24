import os
from multiprocessing import Process, Queue
from pathlib import Path

import evo.main_ape as main_ape
import numpy as np
import torch
from evo.core import sync
from evo.core.metrics import PoseRelation
from evo.core.trajectory import PoseTrajectory3D
from evo.tools import file_interface

from dpvo.config import cfg
from dpvo.dpvo import DPVO
from dpvo.plot_utils import plot_trajectory
from dpvo.stream import image_stream


def load_imu(seqdir):
    """ [t, wx, wy, wz, ax, ay, az] """
    data = np.loadtxt(os.path.join(seqdir, "imu_data.csv"), delimiter=",", skiprows=1)
    return data[:, [0, 4, 5, 6, 1, 2, 3]]


def load_groundtruth(path, T_cb=None):
    """ camera poses, or IMU poses if T_cb is given """
    traj = file_interface.read_tum_trajectory_file(path)
    if T_cb is not None:
        traj.transform(T_cb, right_mul=True)
    return traj


@torch.no_grad()
def run(cfg, network, seqdir, stride=1, viz=False):

    slam = None

    tstamps = np.loadtxt(os.path.join(seqdir, "cam_timestamps.txt"))
    queue = Queue(maxsize=8)
    reader = Process(target=image_stream, args=(queue, os.path.join(seqdir, "images"), stride, 0, tstamps))
    reader.start()

    while 1:
        (t, image, intrinsics) = queue.get()
        if t < 0: break

        image = torch.from_numpy(image).permute(2,0,1).cuda()
        intrinsics = torch.from_numpy(intrinsics).cuda()

        if slam is None:
            slam = DPVO(cfg, network, ht=image.shape[1], wd=image.shape[2], viz=viz)
            if cfg.ENABLE_IMU:
                slam.set_imu(load_imu(seqdir))

        slam(t, image, intrinsics)

    reader.join()

    return slam.terminate()


def ate(traj_ref, traj_est, correct_scale):
    traj_ref, traj_est = sync.associate_trajectories(traj_ref, traj_est)
    result = main_ape.ape(traj_ref, traj_est, PoseRelation.translation_part, align=True, correct_scale=correct_scale)
    return result.stats["rmse"]


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--network', type=str, default='360dvo.pth')
    parser.add_argument('--config', default="config/hilti.yaml")
    parser.add_argument('--stride', type=int, default=1)
    parser.add_argument('--viz', action="store_true")
    parser.add_argument('--trials', type=int, default=1)
    parser.add_argument('--hiltidir', default="datasets/HILTI", help="contains <scene>_pano")
    parser.add_argument('--gtdir', default="datasets/HILTI/groundtruth", help="contains <scene>.txt")
    parser.add_argument('--scenes', nargs='+', default=["floor_1_2025-05-05_run_1"])
    parser.add_argument('--plot', action="store_true")
    parser.add_argument('--opts', nargs='+', default=[])
    parser.add_argument('--save_trajectory', action="store_true")
    args = parser.parse_args()

    cfg.merge_from_file(args.config)
    cfg.merge_from_list(args.opts)

    print("\nRunning with config...")
    print(cfg, "\n")

    torch.manual_seed(1234)

    results = {}
    for scene in args.scenes:
        seqdir = os.path.join(args.hiltidir, f"{scene}_pano")
        T_cb = np.linalg.inv(np.array(cfg.T_BC).reshape(4, 4)) if cfg.ENABLE_IMU else None
        traj_ref = load_groundtruth(os.path.join(args.gtdir, f"{scene}.txt"), T_cb)

        scene_results = []
        for i in range(args.trials):
            poses, tstamps = run(cfg, args.network, seqdir, args.stride, args.viz)

            traj_est = PoseTrajectory3D(
                positions_xyz=poses[:,:3],
                orientations_quat_wxyz=poses[:, [6, 3, 4, 5]],
                timestamps=tstamps)

            ate_se3 = ate(traj_ref, traj_est, correct_scale=False)
            ate_sim3 = ate(traj_ref, traj_est, correct_scale=True)
            print(f"{scene} trial {i+1}: ATE SE3 {ate_se3:.4f} m, Sim3 {ate_sim3:.4f} m")

            if args.plot:
                Path("trajectory_plots").mkdir(exist_ok=True)
                plot_trajectory(traj_est, traj_ref, f"Hilti {scene} Trial #{i+1} (ATE: {ate_se3:.03f})",
                                f"trajectory_plots/Hilti_{scene}_Trial{i+1:02d}.pdf", align=True, correct_scale=False, plane="xy")

            if args.save_trajectory:
                Path("saved_trajectories").mkdir(exist_ok=True)
                file_interface.write_tum_trajectory_file(f"saved_trajectories/Hilti_{scene}_Trial{i+1:02d}.txt", traj_est)

            scene_results.append((ate_se3, ate_sim3))

        results[scene] = np.median(np.array(scene_results), axis=0)

    print()
    for scene, (se3, sim3) in results.items():
        print(f"{scene:28s} SE3 {se3:.4f}  Sim3 {sim3:.4f}")
    print(f"{'AVG':28s} SE3 {np.mean([r[0] for r in results.values()]):.4f}  Sim3 {np.mean([r[1] for r in results.values()]):.4f}")
