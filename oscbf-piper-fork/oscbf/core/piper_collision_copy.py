"""Sphere collision model for the AgileX Piper.

Positions are in each link's kinematic frame (NOT COM frame), in metres.

Two collision layers:

1) Dense collision geometry
   - Used for obstacle avoidance / environment CBFs

2) Reduced self-collision model
   - Used only for robot self-collision constraints
   - Fewer spheres -> fewer false constraints
"""

############################
# Dense collision geometry #
############################

link1_pos = (
    (+0.0001, +0.0020, -0.0065),
)
link1_radii = (0.036,)

link2_pos = (
    (+0.0170, -0.0165, +0.0000),
    (+0.1425, -0.0165, +0.0000),
    (+0.2680, -0.0165, +0.0000),
)
link2_radii = (0.049, 0.049, 0.049)

link3_pos = (
    (-0.0131, -0.1717, +0.0004),
    (-0.0131, -0.0924, +0.0004),
    (-0.0131, -0.0131, +0.0004),
)
link3_radii = (0.043, 0.043, 0.043)

link4_pos = (
    (-0.0015, +0.0020, -0.0038),
)
link4_radii = (0.031,)

link5_pos = (
    (+0.0000, -0.0595, -0.0020),
    (+0.0000, -0.0070, -0.0020),
)
link5_radii = (0.030, 0.030)

link6_pos = (
    (-0.0047, +0.0000, +0.0685),
    (-0.0047, +0.0000, +0.0833),
)
link6_radii = (0.072, 0.072)

positions_list = (
    link1_pos,
    link2_pos,
    link3_pos,
    link4_pos,
    link5_pos,
    link6_pos,
    
)



radii_list = (
    link1_radii,
    link2_radii,
    link3_radii,
    link4_radii,
    link5_radii,
    link6_radii,
)

piper_collision_data = {
    "positions": positions_list,
    "radii": radii_list,
}

##################################
# Reduced self collision spheres #
##################################

# Sphere 0 : shoulder/base

link1_pos_sc = (
    (0.0001, 0.0020, -0.0065),
)
link1_radii_sc = (
    0.070,
)

# Sphere 1 : upper arm center

link2_pos_sc = (
    (0.1425, -0.0165, 0.0000),
)
link2_radii_sc = (
    0.070,
)

# Sphere 2 : elbow region

link3_pos_sc = (
    (-0.0131, -0.0924, 0.0004),
)
link3_radii_sc = (
    0.065,
)

# link4 intentionally omitted

link4_pos_sc = ()
link4_radii_sc = ()

# Sphere 3 : forearm

link5_pos_sc = (
    (0.0000, -0.0070, -0.0020),
)
link5_radii_sc = (
    0.055,
)

# Sphere 4 : wrist / merged gripper

link6_pos_sc = (
    (-0.0047, 0.0000, 0.0833),
)
link6_radii_sc = (
    0.085,
)

positions_list_sc = (
    link1_pos_sc,
    link2_pos_sc,
    link3_pos_sc,
    link4_pos_sc,
    link5_pos_sc,
    link6_pos_sc,
)

radii_list_sc = (
    link1_radii_sc,
    link2_radii_sc,
    link3_radii_sc,
    link4_radii_sc,
    link5_radii_sc,
    link6_radii_sc,
)

##########################
# Self collision pairs   #
##########################

pairs_sc = (
    (0, 4),   # shoulder ↔ wrist
    (0, 3),   # shoulder ↔ forearm
    (1, 4),   # upper arm ↔ wrist
    (1, 3),   # upper arm ↔ forearm
    (2, 4),   # elbow ↔ wrist
)

piper_self_collision_data = {
    "positions": positions_list_sc,
    "radii": radii_list_sc,
    "pairs": pairs_sc,
}

##########################
# Base collision model   #
##########################

base_self_collision_data = {
    "position": (0.0, 0.0, 0.05),
    "radius": 0.12,
    "indices": (2,3,4),
}
