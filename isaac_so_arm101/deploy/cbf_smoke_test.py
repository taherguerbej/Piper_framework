import numpy as np
import jax
import jax.numpy as jnp

from cbfpy import CBF

from oscbf.core.manipulator import load_piper
from piper_deploy_policy import PiperDeployCBFConfig

# --------------------------------------------------
# Build OSCBF
# --------------------------------------------------

robot = load_piper()

cbf = CBF.from_config(
    PiperDeployCBFConfig(robot)
)

safety_filter = jax.jit(cbf.safety_filter)

print("CBF initialized.")

# --------------------------------------------------
# Test state = Piper default pose
# --------------------------------------------------

q = np.array([
    0.0,
    0.8,
   -1.2,
    0.0,
   -0.6,
    0.0,
], dtype=np.float32)

# output from our policy smoke test
qdot_des = np.array([
    1.43446103,
    4.03143108,
    0.19065846,
   -1.20874122,
    0.85122548,
    0.37559271,
], dtype=np.float32)

print("\nq:")
print(q)

print("\nqdot_des:")
print(qdot_des)

# --------------------------------------------------
# Run OSCBF
# --------------------------------------------------

qdot_safe = np.asarray(
    safety_filter(
        jnp.asarray(q),
        jnp.asarray(qdot_des)
    )
)

print("\nqdot_safe:")
print(qdot_safe)

print("\nshape:", qdot_safe.shape)
print("finite:", np.isfinite(qdot_safe).all())
