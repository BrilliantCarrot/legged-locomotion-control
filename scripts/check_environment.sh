#!/usr/bin/env bash
set -u

echo "== OS =="
lsb_release -a 2>/dev/null || true
uname -a
echo

echo "== ROS 2 =="
echo "ROS_DISTRO=${ROS_DISTRO:-<unset>}"
command -v ros2 || true
ros2 pkg list 2>/dev/null | grep -E '^(rclpy|geometry_msgs|nav_msgs|tf2_ros)$' || true
echo

echo "== Python =="
command -v python3 || true
python3 --version
python3 - <<'PY'
import importlib.util

for name in ("torch", "rclpy", "numpy", "matplotlib"):
    spec = importlib.util.find_spec(name)
    print(f"{name}: {'found' if spec else 'missing'}")

try:
    import torch

    print(f"torch_version: {torch.__version__}")
    print(f"torch_cuda_available: {torch.cuda.is_available()}")
    print(f"torch_cuda_version: {torch.version.cuda}")
except Exception as exc:
    print(f"torch_check_error: {exc}")
PY
echo

echo "== NVIDIA =="
command -v nvidia-smi || true
nvidia-smi || true
echo
echo "-- PCI devices --"
lspci | grep -i nvidia || true
echo
echo "-- loaded modules --"
lsmod | grep -i nvidia || true
echo
echo "-- installed driver packages --"
dpkg -l | grep -E 'nvidia-driver|nvidia-dkms|nvidia-kernel|nvidia-utils|libnvidia-compute' || true
echo
echo "-- ubuntu-drivers recommendation --"
ubuntu-drivers devices || true
echo

echo "== Isaac candidates =="
find /home/lyj -maxdepth 4 \
  \( -name 'isaaclab.sh' -o -name 'isaac-sim.sh' -o -name 'python.sh' \) \
  -print 2>/dev/null | sort
