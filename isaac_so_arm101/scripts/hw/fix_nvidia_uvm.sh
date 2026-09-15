#!/usr/bin/env bash
# Recover CUDA after a GPU crash left nvidia_uvm unusable (STEP47/48): reload the module and
# recreate its device nodes (nvidia-modprobe is not installed on this box). Needs root.
# Does not touch nvidia / nvidia_modeset / nvidia_drm, so the display stays up.
set -u
[ "$(id -u)" = 0 ] || { echo "run with sudo"; exit 2; }
echo "[1] refcount before: $(cat /sys/module/nvidia_uvm/refcnt 2>/dev/null || echo 'not loaded')"
fuser -v /dev/nvidia-uvm 2>/dev/null && { echo "[!] something holds the device -- killing it"; fuser -k /dev/nvidia-uvm; sleep 1; }
rmmod nvidia_uvm 2>&1 && echo "[2] rmmod ok" || { echo "[2] rmmod FAILED"; exit 3; }
modprobe nvidia_uvm 2>&1 && echo "[3] modprobe ok" || { echo "[3] modprobe FAILED"; exit 4; }
M=$(awk '$2=="nvidia-uvm"{print $1}' /proc/devices); echo "[4] nvidia-uvm major = $M"
rm -f /dev/nvidia-uvm /dev/nvidia-uvm-tools
mknod -m 666 /dev/nvidia-uvm c "$M" 0 && mknod -m 666 /dev/nvidia-uvm-tools c "$M" 1 && echo "[5] nodes recreated"
python3 -c "import os; os.close(os.open('/dev/nvidia-uvm', os.O_RDWR)); print('[6] uvm open OK')" || { echo "[6] STILL BROKEN -- next: nvidia-smi --gpu-reset, then reboot"; exit 5; }
echo "FIXED"
