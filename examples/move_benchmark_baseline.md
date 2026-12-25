# Object-move benchmark: recorded numbers

`examples/move_benchmark.rs` (`cargo run --release -p meshes-examples --bin move_benchmark`) times what one moving
object costs a frame as the scene grows. Moving one object must cost the same at any scene size: a stage whose time
grows with `objects` in the `move_one` rows is a scaling bug. `tests/movement_scaling.rs` holds the engine to the same.

**These tables are old.** They were taken on wgpu 30, before the direct light and ray tracing rework. The rows of the
light-field graph, deleted since, are left out. Compare a change with a run of the commit before it, on the same machine.

## How they were captured

* Mesa lavapipe (software Vulkan, 4 CPU cores). The `gpu` column is a processor's time: read it only as a difference
  between rows of one size. The CPU columns (`update`, `flush`, `rt`, `render`) are representative.
* 320x180, 10 measured frames a row after 4 of warm-up, `--segments 6`, 64 point lights.
* `move_benchmark --editor --no-ray-query --sizes 1000,4000,16000,32000 --modes ss --frames 10 --warmup 4 --segments 6`
  (`--no-ray-query` because lavapipe's compiler crashed on ray-query pipelines).

What they show: `move_one` costs about 0.06 ms of CPU (`update` and `flush`) at 1k and at 32k objects. `editor_resync`
inserts every row again after a move, as the editor did then, and grows with the scene. A graph's idle work does not
depend on what moves.

## `grid_default`

Adapter: llvmpipe (LLVM 20.1.2, 256 bits) (Vulkan), graph default (editor mode), 320x180, 10 measured frames per row (median ms; total also p95)

| scene | objects | tris | lights | mode | workload | update | flush | rt | rt_gpu | render | gpu | total | total p95 |
|---|---:|---:|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| grid | 1001 | 144012 | 64 | ss | idle | 0.00 | 0.02 | 0.00 | 0.00 | 3.10 | 147.15 | 150.60 | 163.66 |
| grid | 1001 | 144012 | 64 | ss | move_one | 0.01 | 0.05 | 0.00 | 0.00 | 2.68 | 146.67 | 149.52 | 157.94 |
| grid | 1001 | 144012 | 64 | ss | editor_resync | 0.25 | 0.44 | 0.00 | 0.00 | 3.31 | 143.81 | 147.10 | 163.14 |
| grid | 4001 | 576012 | 64 | ss | idle | 0.00 | 0.02 | 0.00 | 0.00 | 4.57 | 257.71 | 262.24 | 273.38 |
| grid | 4001 | 576012 | 64 | ss | move_one | 0.01 | 0.05 | 0.00 | 0.00 | 2.79 | 245.42 | 248.03 | 254.77 |
| grid | 4001 | 576012 | 64 | ss | editor_resync | 0.95 | 0.72 | 0.00 | 0.00 | 4.45 | 247.65 | 253.54 | 272.55 |
| grid | 16001 | 2304012 | 64 | ss | idle | 0.00 | 0.03 | 0.00 | 0.00 | 2.87 | 636.32 | 640.08 | 696.88 |
| grid | 16001 | 2304012 | 64 | ss | move_one | 0.01 | 0.05 | 0.00 | 0.00 | 4.27 | 636.17 | 640.76 | 656.37 |
| grid | 16001 | 2304012 | 64 | ss | editor_resync | 3.78 | 1.79 | 0.00 | 0.00 | 4.37 | 639.81 | 653.05 | 692.32 |
| grid | 32001 | 4608012 | 64 | ss | idle | 0.00 | 0.02 | 0.00 | 0.00 | 2.71 | 1068.20 | 1070.95 | 1127.57 |
| grid | 32001 | 4608012 | 64 | ss | move_one | 0.01 | 0.05 | 0.00 | 0.00 | 2.94 | 1102.68 | 1105.59 | 1141.90 |
| grid | 32001 | 4608012 | 64 | ss | editor_resync | 7.30 | 3.37 | 0.00 | 0.00 | 5.38 | 1071.62 | 1088.31 | 1119.34 |

## After change journals

Same machine and settings.

### RT preparation (`rt` column, CPU ms, meshes untagged)

`SceneDbRayTracing::prepare` reads SceneDB change journals: idle frames do no per-object work, and a move
patches just those TLAS instances. What `move_one` still cost then was wgpu's full TLAS rebuild.

| scene | objects | workload | before | after |
|---|---:|---|---:|---:|
| cathedral_large | 16 | idle | 6.43 | **0.01** |
| cathedral_large | 16 | move_one | 6.57 | **0.52** |
| grid | 1k | idle | 0.90 | **0.01** |
| grid | 1k | move_one | 1.25 | **0.81** |
| grid | 4k | idle | 1.82 | **0.01** |
| grid | 4k | move_one | 2.86 | **1.55** |
| grid | 16k | idle | 5.12 | **0.01** |
| grid | 16k | move_one | 9.00 | **4.75** |
| grid | 32k | idle | 9.61 | **0.01** |
| grid | 32k | move_one | 16.64 | **7.99** |

### Moving lights (default/editor graph, 1k objects, every light moves every frame)

`--editor --no-ray-query --workloads idle,move_lights --lights N`.
Every light is now culled and shaded (previously only rows below 64 in the
default graph). CPU cost of the moves (`update` + `flush`):

| lights | update + flush (ms) |
|---:|---:|
| 64 | 0.33 |
| 1024 | 0.65 |
| 4096 | 1.49 |

### Object batch on idle frames (default/editor graph, 32k objects)

The sort/group/range pipeline is skipped while `static_objects` and
`materials` are unchanged (SceneDB content generation), after one settling
frame:

| workload | ObjectBatch CPU (ms) | render CPU (ms) |
|---|---:|---:|
| move_one | 1.77 | 4.30 |
| idle | **0.45** | **2.22** |
