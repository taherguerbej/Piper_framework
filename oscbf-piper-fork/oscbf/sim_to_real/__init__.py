"""sim_to_real: hardware bridge for running OSCBF on the real Piper.

Modules:
  piper_real_env  - PiperRealEnv: hardware backend mirroring the sim env API
  control_loop    - run_oscbf_loop: backend-agnostic loop (sim OR real)
  startup         - run ONCE to connect + reset (the single power-cycle)
  first_motion    - careful first tiny motion + write-latency measurement
  run_real        - full OSCBF closed loop on hardware (joint-space target)
"""
