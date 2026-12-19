#!/usr/bin/env python3
"""One character image -> TripoSR vertex-color GLB (CPU)."""
import os, sys, time, types
name = sys.argv[1]
os.makedirs("out", exist_ok=True)
import numpy as np
import torch
torch.set_num_threads(os.cpu_count() or 4)
print("threads", torch.get_num_threads(), flush=True)
from skimage import measure
shim = types.ModuleType("torchmcubes")
def marching_cubes(vol, thr):
    v, f, _, _ = measure.marching_cubes(
        vol.detach().cpu().numpy().astype(np.float64), level=float(thr))
    return (torch.from_numpy(np.ascontiguousarray(v, dtype=np.float32)),
            torch.from_numpy(np.ascontiguousarray(f, dtype=np.int64)))
shim.marching_cubes = marching_cubes
sys.modules["torchmcubes"] = shim
sys.path.insert(0, "TripoSR")
for m in ("rembg", "moderngl", "xatlas"):
    stub = types.ModuleType(m)
    stub.__file__ = f"/tmp/{m}_stub.py"; stub.__path__ = []
    stub.__spec__ = None; stub.__all__ = []
    sys.modules[m] = stub
from PIL import Image
from tsr.system import TSR

t = time.time()
model = TSR.from_pretrained("stabilityai/TripoSR",
                            config_name="config.yaml",
                            weight_name="model.ckpt")
model.renderer.set_chunk_size(8192)
model.to("cpu"); model.eval()
print("model loaded", round(time.time() - t), "s", flush=True)

im = Image.open(f"prep/{name}.png").convert("RGBA")
s = im.width; inner = int(s * 0.85)
gray = Image.new("RGB", (s, s), (128, 128, 128))
gray.paste(im, mask=im.getchannel("A"))
canvas = Image.new("RGB", (s, s), (128, 128, 128))
canvas.paste(gray.resize((inner, inner)), ((s - inner) // 2, (s - inner) // 2))
t = time.time()
with torch.no_grad():
    codes = model([canvas], device="cpu")
    print("codes", round(time.time() - t), "s", flush=True)
    meshes = model.extract_mesh(codes, True, resolution=320, threshold=50.0)
mesh = meshes[0]
out = f"out/{name}-triposr.glb"
mesh.export(out)
print(name, "verts", len(mesh.vertices), "tris", len(mesh.faces),
      "bounds", mesh.bounds.tolist(), "mb",
      round(os.path.getsize(out) / 1e6, 2),
      "total sec", round(time.time() - t), flush=True)

# proof render front/side/top
from PIL import ImageDraw
v = np.asarray(mesh.vertices, dtype=np.float64); f = np.asarray(mesh.faces)
try:
    c = np.asarray(mesh.visual.vertex_colors)[:, :3].astype(np.float64) / 255.0
except Exception:
    c = np.full((len(v), 3), 0.75)
ctr = (v.min(0) + v.max(0)) / 2
half = np.maximum((v.max(0) - v.min(0)) / 2, 1e-9)
p = (v - ctr) / half
CW, CH = 340, 420
sheet = Image.new("RGB", (CW * 3, CH), (174, 216, 245))
dr = ImageDraw.Draw(sheet)
for k, (ax, ay, az, label) in enumerate(
        [(0, 1, 2, "front +Z"), (2, 1, 0, "side +X"), (0, 2, 1, "top +Y")]):
    order = np.argsort(p[f, az].mean(1))
    sx = k * CW + CW / 2; sy = CH / 2; sc = min(CW, CH) * 0.44
    for ti in order:
        tri = f[ti]
        pts = [(sx + p[i, ax] * sc, sy - p[i, ay] * sc) for i in tri]
        dr.polygon(pts, fill=tuple(
            int(x * 255) for x in np.clip(c[tri].mean(0), 0, 1)))
    dr.text((k * CW + 10, 10), f"{name} {label}", fill=(20, 50, 80))
sheet.save(f"out/proof-{name}.png")
print("proof saved", flush=True)
