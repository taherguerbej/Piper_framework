"""robot_ops: the single, safe, structured entry point for the real Piper.

Safety-critical logic (gated enable, hold-on-exit, homing, barrier config)
exists in exactly ONE place here and every entry point uses it. The legacy
`oscbf.sim_to_real` runners remain on disk as an archive; this package imports
the verified-current `PiperRealEnv` from there and supersedes the runners.

Modules:
  preflight  - READ-ONLY health checks (never enables)
  safety     - gated_enable / SafeSession / check_health (THE one enable path)
  homing     - HOME_POSE_OPEN + relaxed homing filter + go_home
  config     - barrier-set dataclasses & shared defaults
  barriers   - JAX CBF configs built from config dataclasses
  brains     - nominal policies (OU walk, min-jerk waypoints) + AccelLimiter
  runners    - the `run smooth` / `run random` loops (sim + real)
  mirror     - READ-ONLY digital twin

CLI: python -m oscbf.robot_ops <connect|status|mirror|enable|home|off|run>
"""
