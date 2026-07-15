import os
import re
from robosuite.models.objects import MujocoXMLObject

import pathlib

absolute_path = pathlib.Path(__file__).parent.parent.parent.absolute()

from libero.libero.envs.base_object import register_object


class SortingPrimitiveObject(MujocoXMLObject):
    def __init__(self, name, obj_name, joints=[dict(type="free", damping="0.0005")]):
        super().__init__(
            os.path.join(
                str(absolute_path),
                f"assets/custom_sorting_objects/{obj_name}/{obj_name}.xml",
            ),
            name=name,
            joints=joints,
            obj_type="all",
            duplicate_collision_geoms=False,
        )
        self.category_name = "_".join(
            re.sub(r"([A-Z0-9])", r" \1", self.__class__.__name__).split()
        ).lower()
        self.rotation = (0.0, 0.0)
        self.rotation_axis = "z"
        self.object_properties = {"vis_site_names": {}}


@register_object
class SortingCubeRed(SortingPrimitiveObject):
    def __init__(
        self,
        name="sorting_cube_red",
        obj_name="sorting_cube_red",
        joints=[dict(type="free", damping="0.0005")],
    ):
        super().__init__(name=name, obj_name=obj_name, joints=joints)


@register_object
class SortingCubeGreen(SortingPrimitiveObject):
    def __init__(
        self,
        name="sorting_cube_green",
        obj_name="sorting_cube_green",
        joints=[dict(type="free", damping="0.0005")],
    ):
        super().__init__(name=name, obj_name=obj_name, joints=joints)


@register_object
class SortingCubeBlue(SortingPrimitiveObject):
    def __init__(
        self,
        name="sorting_cube_blue",
        obj_name="sorting_cube_blue",
        joints=[dict(type="free", damping="0.0005")],
    ):
        super().__init__(name=name, obj_name=obj_name, joints=joints)


@register_object
class SortingBinRed(SortingPrimitiveObject):
    def __init__(
        self,
        name="sorting_bin_red",
        obj_name="sorting_bin_red",
        joints=[dict(type="free", damping="0.0005")],
    ):
        super().__init__(name=name, obj_name=obj_name, joints=joints)


@register_object
class SortingBinGreen(SortingPrimitiveObject):
    def __init__(
        self,
        name="sorting_bin_green",
        obj_name="sorting_bin_green",
        joints=[dict(type="free", damping="0.0005")],
    ):
        super().__init__(name=name, obj_name=obj_name, joints=joints)


@register_object
class SortingBinBlue(SortingPrimitiveObject):
    def __init__(
        self,
        name="sorting_bin_blue",
        obj_name="sorting_bin_blue",
        joints=[dict(type="free", damping="0.0005")],
    ):
        super().__init__(name=name, obj_name=obj_name, joints=joints)
