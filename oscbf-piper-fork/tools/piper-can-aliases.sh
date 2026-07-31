# Piper CAN helpers. Source from ~/.bashrc:
#     source /mnt/data/oscbf-piper-fork/tools/piper-can-aliases.sh
#
# These act on ALL CAN interfaces by link TYPE, not by name, so they work
# whether the interfaces are called can0/can1 or (with tools/70-piper-can.rules
# installed) can_left/can_right.
#
# WHY name-independent: the old `canup`/kill-switch aliases hardcoded `can0`.
# On the dual rig that downs only ONE arm - the other keeps its last commanded
# velocity until its own watchdog trips. `canoff` drops both.

_piper_can_ifaces() {
  ip -br link show type can 2>/dev/null | awk '{print $1}'
}

# Bring every CAN interface up at the Piper's 1 Mbit/s bitrate (idempotent).
canup() {
  local ifc
  for ifc in $(_piper_can_ifaces); do
    sudo ip link set "$ifc" up type can bitrate 1000000 2>/dev/null \
      || sudo ip link set "$ifc" up 2>/dev/null
    echo "canup: $ifc up"
  done
}

# KILL SWITCH: drop every CAN interface at once (both arms).
canoff() {
  local ifc
  for ifc in $(_piper_can_ifaces); do
    sudo ip link set "$ifc" down
    echo "canoff: $ifc DOWN"
  done
}

# Show which adapter is which arm (read-only).
canwho() {
  python -m oscbf.dual_arm.can_ports
}
