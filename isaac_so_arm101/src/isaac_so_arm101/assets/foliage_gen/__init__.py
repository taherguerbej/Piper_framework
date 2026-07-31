"""Procedural articulated foliage asset for the leaf-displacement task.

Importing :mod:`.generator` bootstraps the USD bindings, which may re-execute
the interpreter once (see :mod:`.usd_env`), so it is deliberately NOT imported
here -- pull it in explicitly::

    from isaac_so_arm101.assets.foliage_gen.generator import FoliageGenCfg, build_foliage_usd

:mod:`.foliage_cfg` additionally requires ``isaaclab``.
"""
