"""ONE-TIME startup: connect + reset the Piper. Run this once per session.

    python3 -i -m oscbf.sim_to_real.startup

The reset (piper_init.reset_arm) is the ONE power-cycle - the arm briefly
depowers and will sag/drop. This script prompts before that so you can put the
arm in a safe (compact / supported) pose first.

After this runs, the arm is enabled + in CAN_COMMAND mode and HOLDING. Because
PiperRealEnv.enable() is conditional, later control scripts will see the arm is
already ready and SKIP the reset - so they won't drop it again.

Run with -i to keep `env` alive interactively:
    >>> env.get_joint_state()
    >>> env.hold()
"""

from piper_control import piper_connect

from oscbf.sim_to_real.piper_real_env import PiperRealEnv

# If/when you confirm the mount, set this (e.g. ArmInstallationPos.UPRIGHT).
# from piper_control import piper_interface
# INSTALLATION_POS = piper_interface.ArmInstallationPos.UPRIGHT
INSTALLATION_POS = None


def main():
    print("=" * 64)
    print("Piper startup: CAN up -> create env -> ONE reset/enable")
    print("=" * 64)

    # 1. Bring up CAN
    print("\n[1/3] activating CAN...")
    ports = piper_connect.find_ports()
    print(f"      found ports: {ports}")
    piper_connect.activate(ports)
    active = piper_connect.active_ports()
    print(f"      active ports: {active}")
    if not active:
        raise SystemExit(
            "No active CAN ports. Is the Piper connected and powered on?"
        )

    # 2. Create env (motion-safe: connects + reads, does NOT enable)
    print("\n[2/3] creating PiperRealEnv (no motion, not enabled)...")
    env = PiperRealEnv(
        can_port="can0",
        qdot_max=0.3,                  # conservative; raise later
        dt=0.01,                       # 100 Hz
        installation_pos=INSTALLATION_POS,
        verbose=True,
    )

    # 3. The ONE reset/enable (drop happens here)
    print("\n[3/3] about to RESET + ENABLE the arm.")
    print("      *** The arm will briefly depower and may SAG/DROP. ***")
    print("      Put it in a compact/supported pose now.")
    try:
        input("      Press Enter to reset+enable (Ctrl-C to abort)... ")
    except KeyboardInterrupt:
        print("\n      aborted; arm left untouched (not enabled).")
        return env
    env.enable()  # conditional: resets only if not already ready

    print("\nStartup complete. Arm enabled + holding.")
    print("`env` is available. Examples:")
    print("    env.get_joint_state()")
    print("    env.hold()          # freeze in place (safe)")
    print("    env.power_off()     # ONLY when supported - arm DROPS")
    return env


if __name__ == "__main__":
    env = main()  # noqa: F841  (kept in namespace for `python3 -i`)
