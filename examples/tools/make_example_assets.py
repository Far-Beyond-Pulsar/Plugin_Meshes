#!/usr/bin/env python3
"""Makes the examples' ship, shipping container and moon pictures.

Everything is built here from shapes and noise, so it is under the
repository's licence. Run with Blender's Python and numpy
(`pip install bpy numpy`): `python tools/make_example_assets.py`.
"""

import math
import tempfile
from pathlib import Path

import bpy
import numpy as np

EXAMPLES = Path(__file__).resolve().parent.parent


def save_image(name, pixels, path, pack=False):
    """`pixels` is height x width x 4 in 0..1, first row at the top."""
    height, width = pixels.shape[:2]
    image = bpy.data.images.new(name, width, height, alpha=True)
    image.pixels = np.ascontiguousarray(pixels[::-1], dtype=np.float32).ravel()
    image.filepath_raw = str(path)
    image.file_format = "PNG"
    image.save()
    if pack:
        image.pack()
    return image


def noise(size, seed, octaves):
    rng = np.random.default_rng(seed)
    total = np.zeros((size, size))
    for octave in range(octaves):
        cells = 4 << octave
        grid = rng.random((cells + 1, cells + 1))
        at = np.linspace(0, cells, size, endpoint=False)
        i = at.astype(int)
        f = at - i
        f = f * f * (3 - 2 * f)
        top = grid[np.ix_(i, i)] * (1 - f) + grid[np.ix_(i, i + 1)] * f
        bottom = grid[np.ix_(i + 1, i)] * (1 - f) + grid[np.ix_(i + 1, i + 1)] * f
        total += (top * (1 - f[:, None]) + bottom * f[:, None]) / (2 ** octave)
    return total / total.max()


def moon(size, seed, tint, path):
    y, x = (np.mgrid[0:size, 0:size] + 0.5) / size * 2 - 1
    shade = 0.35 + 0.55 * noise(size, seed, 7)
    rng = np.random.default_rng(seed)
    for _ in range(120):
        cx, cy = rng.uniform(-0.9, 0.9, 2)
        radius = 0.008 + 0.09 * rng.random() ** 3
        d = np.hypot(x - cx, y - cy) / radius
        shade -= 0.14 * np.clip(1 - d, 0, 1)
        shade += 0.18 * np.exp(-((d - 1) * 5) ** 2)
    distance = np.hypot(x, y)
    shade *= 0.75 + 0.25 * np.sqrt(np.clip(1 - (distance / 0.98) ** 2, 0, 1))
    rgba = np.zeros((size, size, 4), dtype=np.float32)
    rgba[..., :3] = np.clip(shade[..., None] * np.array(tint), 0, 1)
    rgba[..., 3] = np.clip((0.98 - distance) * size / 4, 0, 1)
    save_image(path.stem, rgba, path)


def panels(size, seed, base, scratch, name):
    """A panelled, slightly stained paint."""
    shade = 0.82 + 0.3 * noise(size, seed, 6)
    step = size // 8
    for line in range(0, size, step):
        shade[line:line + 3, :] *= 0.6
        shade[:, line:line + 3] *= 0.6
    rgba = np.ones((size, size, 4), dtype=np.float32)
    rgba[..., :3] = np.clip(shade[..., None] * np.array(base), 0, 1)
    return save_image(name, rgba, scratch / f"{name}.png", pack=True)


def material(name, colour, image=None, metallic=0.2, roughness=0.6):
    made = bpy.data.materials.new(name)
    made.use_nodes = True
    shader = made.node_tree.nodes["Principled BSDF"]
    shader.inputs["Base Color"].default_value = (*colour, 1)
    shader.inputs["Metallic"].default_value = metallic
    shader.inputs["Roughness"].default_value = roughness
    if image:
        texture = made.node_tree.nodes.new("ShaderNodeTexImage")
        texture.image = image
        made.node_tree.links.new(texture.outputs["Color"], shader.inputs["Base Color"])
    return made


def part(add, location, scale, mat, rotation=(0, 0, 0), bevel=0.0, **shape):
    add(location=location, rotation=rotation, **shape)
    made = bpy.context.active_object
    made.scale = scale
    bpy.ops.object.transform_apply(location=False, rotation=True, scale=True)
    made.data.materials.append(mat)
    if bevel:
        modifier = made.modifiers.new("bevel", "BEVEL")
        modifier.width, modifier.segments = bevel, 3
        bpy.ops.object.modifier_apply(modifier=modifier.name)
    return made


def export(path):
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.export_scene.fbx(filepath=str(path), use_selection=True, path_mode="COPY",
                             embed_textures=True)


def ship(scratch):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    hull = material("hull", (0.7, 0.72, 0.75), panels(1024, 1, (0.68, 0.7, 0.74), scratch, "hull"), 0.6, 0.45)
    trim = material("trim", (0.75, 0.18, 0.1), panels(512, 2, (0.78, 0.22, 0.12), scratch, "trim"), 0.3, 0.55)
    glass = material("glass", (0.05, 0.12, 0.2), None, 0.8, 0.1)
    cube, ball, tube, cone = (bpy.ops.mesh.primitive_cube_add, bpy.ops.mesh.primitive_uv_sphere_add,
                              bpy.ops.mesh.primitive_cylinder_add, bpy.ops.mesh.primitive_cone_add)
    # Where the ship is built around.
    cx, cy, cz = 13.13, 1.9, 9.2
    part(ball, (cx, cy, cz), (2.0, 7.0, 1.6), hull, segments=96, ring_count=64)
    part(cone, (cx, cy + 7.3, cz), (1.0, 1.0, 1.0), trim, (-math.pi / 2, 0, 0),
         radius1=1.1, depth=2.7, vertices=64)
    part(ball, (cx, cy + 2.6, cz + 1.25), (0.9, 1.9, 0.8), glass, segments=48, ring_count=32)
    for side in (-1, 1):
        part(cube, (cx + side * 3.3, cy - 2.2, cz - 0.4), (2.9, 1.7, 0.16), hull, (0, 0, side * -0.3), bevel=0.15)
        part(cube, (cx + side * 6.0, cy - 3.4, cz - 0.1), (0.2, 1.5, 0.75), trim, bevel=0.1)
        part(tube, (cx + side * 1.6, cy - 6.2, cz - 0.3), (1, 1, 1), hull, (math.pi / 2, 0, 0),
             radius=0.95, depth=4.6, vertices=64)
        part(tube, (cx + side * 1.6, cy - 8.55, cz - 0.3), (1, 1, 1), trim, (math.pi / 2, 0, 0),
             radius=0.7, depth=0.12, vertices=64)
    part(cube, (cx, cy - 4.2, cz + 2.2), (0.16, 1.7, 1.6), trim, (0.25, 0, 0), bevel=0.1)
    # The examples draw a model's own coordinates, so those are what matter:
    # one mesh a material, with the ship about 200 units long.
    for made_of in (hull, trim, glass):
        parts = [o for o in bpy.context.scene.objects if o.data.materials[0] == made_of]
        bpy.ops.object.select_all(action="DESELECT")
        for made in parts:
            made.select_set(True)
        bpy.context.view_layer.objects.active = parts[0]
        if len(parts) > 1:
            bpy.ops.object.join()
        shape = bpy.context.view_layer.objects.active
        shape.data.transform(shape.matrix_world)
        shape.matrix_world.identity()
        for vertex in shape.data.vertices:
            vertex.co = ((vertex.co.x - cx) * 12 + 1.8, (vertex.co.y - cy) * 12 + 56.0,
                         (vertex.co.z - cz) * 12 - 20.4)
    export(EXAMPLES / "assets" / "test.fbx")


def container(scratch):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    paint = material("container", (0.1, 0.25, 0.55), panels(1024, 3, (0.13, 0.3, 0.6), scratch, "paint"), 0.4, 0.55)
    cube = bpy.ops.mesh.primitive_cube_add
    parts = [part(cube, (0, 0.41, 1.28), (3.1, 1.2, 1.24), paint, bevel=0.03)]
    ribs = 24
    for i in range(ribs):
        x = -2.95 + 5.9 * i / (ribs - 1)
        for y in (-0.83, 1.65):
            parts.append(part(cube, (x, y, 1.28), (0.055, 0.06, 1.15), paint))
    for x in (-3.14, 3.14):
        for y in (-0.81, 1.63):
            parts.append(part(cube, (x, y, 1.28), (0.08, 0.08, 1.31), paint, bevel=0.02))
    bpy.ops.object.select_all(action="DESELECT")
    for made in parts:
        made.select_set(True)
    bpy.context.view_layer.objects.active = parts[0]
    bpy.ops.object.join()
    export(EXAMPLES / "models" / "source" / "container with textures.fbx")


def main():
    with tempfile.TemporaryDirectory() as scratch:
        ship(Path(scratch))
        container(Path(scratch))
    clouds = EXAMPLES / "assets" / "cloud-engine"
    moon(512, 11, (0.93, 0.93, 0.92), clouds / "luna-full-moon-mask.png")
    moon(512, 29, (0.9, 0.74, 0.6), clouds / "luna-earth-moon2-512.png")


if __name__ == "__main__":
    main()
