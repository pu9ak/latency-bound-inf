#!/usr/bin/env bash
# Everything that harness/native/robot.cpp needs: MuJoCo, the Panda arm, KITTI and ALOHA inputs.
# Needs about 2 GB while it runs and 700 MB afterwards. Uses no GPU.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=${1:-/data/projects/pulak}
out=$root/clips/robot
env=$root/opt/mujoco/venv
menagerie=$root/src/mujoco_menagerie
work=$(mktemp -d "$root/clips/robot-download.XXXX")
trap 'rm -rf "$work"' EXIT

[ -x "$env/bin/python" ] || uv venv --python 3.12 "$env"
uv pip install --python "$env/bin/python" mujoco==4.2.0 numpy pillow av
if [ ! -d "$menagerie/franka_emika_panda" ]; then
  git init -q "$menagerie"
  git -C "$menagerie" remote add origin https://github.com/google-deepmind/mujoco_menagerie
  git -C "$menagerie" sparse-checkout set franka_emika_panda
  git -C "$menagerie" fetch -q --depth 1 --filter=blob:none origin 0b8773ab17a2472e819ac366cd9f73d4df352435
  git -C "$menagerie" checkout -q FETCH_HEAD
fi

if [ ! -f "$out/right.gray" ]; then
  curl -fsS -o "$work/kitti.zip" https://s3.eu-central-1.amazonaws.com/avg-kitti/raw_data/2011_09_26_drive_0048/2011_09_26_drive_0048_sync.zip
  echo "f6e24b0fa8633963bb09ca0bba8a5f3b5708de6dee483c0209b087934ee8e939  $work/kitti.zip" | sha256sum -c -
  "$env/bin/python" "$here/robot_inputs.py" kitti "$work/kitti.zip" "$out"
fi
revision=b144896feb1f37398a862927b22cd3abdf005a6b
for camera in cam_high cam_left_wrist cam_right_wrist cam_low; do
  [ -f "$out/$camera.rgb" ] && continue
  curl -fsSL -o "$work/$camera.mp4" "https://huggingface.co/datasets/lerobot/aloha_static_coffee/resolve/$revision/videos/observation.images.$camera/chunk-000/file-000.mp4"
  "$env/bin/python" "$here/robot_inputs.py" aloha "$work/$camera.mp4" "$out" --name "$camera"
  rm "$work/$camera.mp4"
done
[ -f "$out/tracking/depth.f32" ] ||  # Mesa's last device is its software renderer: no GPU
  MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=${SOFTWARE_EGL_DEVICE:-3} \
    __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json \
    "$env/bin/python" "$here/robot_inputs.py" tracking "$menagerie" "$out"
du -sh "$out"
