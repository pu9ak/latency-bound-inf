"""Inputs of the robot's CPU tasks (harness/native/robot.cpp), made once and kept off git.

    setup/robot_inputs.sh        # downloads the sources, then runs this file

Writes into OUT:
- KITTI raw drive 2011_09_26_0048 (22 frames at 10 Hz; CC BY-NC-SA 3.0): scans.bin/.txt, the
  LiDAR points of every frame in the car's frame; aligned/scans.bin/.txt, the same in the frame
  of the first scan, by the recorded GPS/IMU positions; left.gray, right.gray, stereo.txt, the
  rectified grey stereo pairs.
- lerobot/aloha_static_coffee (MIT): cam_*.rgb, 2 s of each of the robot's four 640x480 cameras.
- tracking/: scene.xml, MuJoCo Menagerie's Panda with a red target on a circle of 4 cm radius and
  a fixed camera; color.rgb and depth.f32, 656x656 pictures of one round of the target. They are
  rendered on the CPU (Mesa), so that the run itself needs no GPU for them.
"""

import argparse
import math
import zipfile
from pathlib import Path

import numpy as np

SIDE = 656
RADIUS_M, ROUND_S, PERIOD_S = 0.04, 4.0, 0.05  # EdgePace gives the radius and the period
CENTRE = (0.50, 0.0, 0.30)


def kitti(archive: Path, out: Path) -> None:
    import io

    from PIL import Image

    with zipfile.ZipFile(archive) as z:
        names = sorted(n for n in z.namelist() if n.endswith((".bin", ".png", ".txt")))

        def files(part: str) -> list[bytes]:
            return [z.read(n) for n in names if f"/{part}/data/" in n]

        scans = [np.frombuffer(b, np.float32).reshape(-1, 4) for b in files("velodyne_points")]
        oxts = [np.array(b.split(), float) for b in files("oxts")]
        pairs = {
            side: [np.asarray(Image.open(io.BytesIO(b)).convert("L")) for b in files(folder)]
            for side, folder in (("left", "image_00"), ("right", "image_01"))
        }

    def pose(o: np.ndarray) -> np.ndarray:  # KITTI devkit, convertOxtsToPose
        lat, lon, alt, roll, pitch, yaw = o[:6]
        scale, earth = math.cos(math.radians(oxts[0][0])), 6378137
        place = [scale * math.radians(lon) * earth,
                 scale * earth * math.log(math.tan(math.radians(90 + lat) / 2)), alt]  # fmt: skip
        cr, sr, cp, sp = math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch)
        cy, sy = math.cos(yaw), math.sin(yaw)
        rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
        ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
        rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
        result = np.eye(4)
        result[:3, :3], result[:3, 3] = rz @ ry @ rx, place
        return result

    first = np.linalg.inv(pose(oxts[0]))
    aligned = []
    for scan, o in zip(scans, oxts, strict=True):
        moved = scan.copy()
        m = first @ pose(o)
        moved[:, :3] = scan[:, :3] @ m[:3, :3].T + m[:3, 3]
        aligned.append(moved)
    (out / "aligned").mkdir(exist_ok=True)
    for folder, data in ((out, scans), (out / "aligned", aligned)):
        np.concatenate(data).tofile(folder / "scans.bin")
        (folder / "scans.txt").write_text("".join(f"{len(s)}\n" for s in data))
    height, width = pairs["left"][0].shape
    (out / "stereo.txt").write_text(f"{width} {height}\n")
    for side, images in pairs.items():
        np.stack(images).tofile(out / f"{side}.gray")
    print(f"kitti: {len(scans)} scans of about {len(scans[0])} points, pairs {width}x{height}")


def aloha(video: Path, name: str, out: Path) -> None:
    import av

    frames = []
    with av.open(str(video)) as container:
        for i, frame in enumerate(container.decode(video=0)):
            if i >= 300:  # the episode starts with a still robot
                frames.append(frame.to_ndarray(format="rgb24"))
            if len(frames) == 60:
                break
    pictures = np.stack(frames)
    if pictures.shape != (60, 480, 640, 3):
        raise SystemExit(f"{name}: unexpected pictures {pictures.shape}")
    pictures.tofile(out / f"{name}.rgb")
    print(f"aloha: {name} {pictures.shape}")


def tracking(menagerie: Path, out: Path) -> None:
    import mujoco

    folder = out / "tracking"
    folder.mkdir(exist_ok=True)
    spec = mujoco.MjSpec.from_file(str(menagerie / "franka_emika_panda/scene.xml"))
    spec.meshdir = str((menagerie / "franka_emika_panda/assets").resolve())
    spec.body("hand").add_site(name="grip", pos=[0, 0, 0.1034])
    target = spec.worldbody.add_body(name="target", mocap=True, pos=CENTRE)
    target.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.02, 0, 0], rgba=[0.9, 0.05, 0.05, 1],
                    contype=0, conaffinity=0)  # fmt: skip
    # In front of the robot, looking down at it from 45 degrees.
    spec.worldbody.add_camera(name="watch", pos=[1.2, 0, 1.0], fovy=45,
                              xyaxes=[0, 1, 0, -math.sqrt(0.5), 0, math.sqrt(0.5)])  # fmt: skip
    spec.visual.global_.offwidth = spec.visual.global_.offheight = SIDE
    model = spec.compile()
    (folder / "scene.xml").write_text(spec.to_xml())
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    color, depth = [], []
    with mujoco.Renderer(model, SIDE, SIDE) as renderer:
        for k in range(round(ROUND_S / PERIOD_S)):
            angle = 2 * math.pi * k * PERIOD_S / ROUND_S
            data.mocap_pos[0] = (CENTRE[0] + RADIUS_M * math.cos(angle),
                                 CENTRE[1] + RADIUS_M * math.sin(angle), CENTRE[2])  # fmt: skip
            mujoco.mj_forward(model, data)
            renderer.update_scene(data, camera="watch")
            color.append(renderer.render().copy())
            renderer.enable_depth_rendering()
            depth.append(renderer.render().copy())
            renderer.disable_depth_rendering()
    np.stack(color).tofile(folder / "color.rgb")
    np.stack(depth).astype(np.float32).tofile(folder / "depth.f32")
    from PIL import Image

    Image.fromarray(color[0]).save(folder / "first.png")
    red = (color[0][..., 0] > 120) & (color[0][..., 1] < 60)
    print(f"tracking: {len(color)} pictures; target covers {red.sum()} pixels of the first")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("what", choices=["kitti", "aloha", "tracking"])
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--name", help="aloha: which camera")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.what == "kitti":
        kitti(args.source, args.out)
    elif args.what == "aloha":
        aloha(args.source, args.name, args.out)
    else:
        tracking(args.source, args.out)


if __name__ == "__main__":
    main()
