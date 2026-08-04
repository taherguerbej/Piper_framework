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

    ( 0.01950, -0.07950, 0.045),
    (-0.00525, -0.05475, 0.045),
    (-0.03000, -0.03000, 0.045),
    (-0.05475, -0.00525, 0.045),
    (-0.07950,  0.01950, 0.045),
)

link6_radii = (
    0.072,
    0.072,

    0.022,
    0.022,
    0.022,
    0.022,
    0.022,
)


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

# Spheres 4-6 : wrist / gripper chain along the gripper jaw-translation axis,
#               which is gripper_base +Y == link6 (-0.707, +0.707, 0) (same
#               diagonal direction as the ZED bar; both share the +45° yaw).
# Spheres 7-11: ZED bar along the mount diagonal in link6 XY.

link6_pos_sc = (
    ( 0.05, -0.043, 0.0470),
    ( 0.00970,  0.00000, 0.0950),
    (-0.05,  0.043, 0.0470),

    ( 0.02300, -0.08450, 0.045),
    (-0.00800, -0.05775, 0.045),
    (-0.03350, -0.03350, 0.045),
    (-0.05775, -0.00800, 0.045),
    (-0.08450,  0.02300, 0.045),
)

link6_radii_sc = (
    0.024,
    0.05,
    0.024,

    0.031,
    0.031,
    0.031,
    0.031,
    0.031,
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
    # shoulder/upper arm/elbow ↔ forearm
    (0,3),
    (1,3),

    # shoulder ↔ wrist trio
    (0,4),
    (0,5),
    (0,6),

    # upper arm ↔ wrist trio
    (1,4),
    (1,5),
    (1,6),

    # elbow ↔ wrist trio
    (2,4),
    (2,5),
    (2,6),

    # shoulder ↔ ZED
    (0,7),
    (0,8),
    (0,9),
    (0,10),
    (0,11),

    # upper arm ↔ ZED
    (1,7),
    (1,8),
    (1,9),
    (1,10),
    (1,11),

    # elbow ↔ ZED
    (2,7),
    (2,8),
    (2,9),
    (2,10),
    (2,11),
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
    "radius": 0.11,
    "indices": (2,3,4),
}

#########################################################
# Fictive right-arm camera: ZED bar mirrored 180° about #
# the link6 z (wrist-roll) axis                          #
#########################################################
# The physical rig's RIGHT arm carries no camera; a fictive one is modelled
# on the OPPOSITE side of the EE from the left arm's real mount (operator
# choice, 2026-07-16). Only the 5 trailing ZED-bar spheres of link6 move
# ((x, y) -> (-x, -y)); wrist/gripper spheres model real hardware, unchanged.


def _mirror_zed_spheres(link6_tuple, n_zed=5):
    keep = link6_tuple[:-n_zed]
    zed = tuple((-x, -y, z) for (x, y, z) in link6_tuple[-n_zed:])
    return keep + zed


link6_pos_zed_mirrored = _mirror_zed_spheres(link6_pos)
link6_pos_sc_zed_mirrored = _mirror_zed_spheres(link6_pos_sc)

piper_collision_data_zed_mirrored = {
    "positions": positions_list[:5] + (link6_pos_zed_mirrored,),
    "radii": radii_list,
}

piper_self_collision_data_zed_mirrored = {
    "positions": positions_list_sc[:5] + (link6_pos_sc_zed_mirrored,),
    "radii": radii_list_sc,
    "pairs": pairs_sc,
}
