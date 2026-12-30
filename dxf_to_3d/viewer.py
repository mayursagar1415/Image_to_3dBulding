"""Self-contained interactive Three.js 3D Home Viewer generator (works offline via file://)."""

from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any


HTML_TEMPLATE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>3D Home Viewer (DXF → 3D)</title>
<style>
  :root { --bg: #e9f0f5; --ink: #1a1a1a; --muted: rgba(26,26,26,0.62); --line: rgba(0,0,0,0.09); }
  * { box-sizing: border-box; }
  html, body { height: 100%; margin: 0; overflow: hidden; background: var(--bg); color: var(--ink);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", system-ui, sans-serif; }
  canvas#c { position: fixed; inset: 0; display: block; }
  #panel {
    position: fixed; top: 20px; left: 20px; z-index: 10; width: 290px; max-height: calc(100vh - 40px);
    overflow-y: auto; background: rgba(255,255,255,0.88); backdrop-filter: blur(18px);
    border: 1px solid var(--line); border-radius: 14px; padding: 16px 18px;
    box-shadow: 0 8px 28px rgba(0,0,0,0.08);
  }
  h1 { margin: 0 0 10px; font-size: 15px; font-weight: 700; }
  .lbl { font-size: 10px; font-weight: 700; color: var(--muted); text-transform: uppercase; letter-spacing: 0.06em; margin: 12px 0 6px; }
  .row { display: flex; flex-wrap: wrap; gap: 6px; }
  .btn { font: inherit; font-size: 12px; padding: 6px 10px; background: #fff; border: 1px solid var(--line);
    border-radius: 8px; cursor: pointer; color: var(--ink); }
  .btn:hover { background: #f8f7f4; }
  .btn.active { background: var(--ink); color: #fff; border-color: var(--ink); }
  #layers { display: flex; flex-direction: column; gap: 4px; font-size: 12px; }
  #stats { margin-top: 12px; font-size: 11px; color: var(--muted); line-height: 1.45; }
</style>
<script type="importmap">
{
  "imports": {
    "three": "https://unpkg.com/three@0.162.0/build/three.module.js",
    "three/addons/": "https://unpkg.com/three@0.162.0/examples/jsm/"
  }
}
</script>
</head>
<body>
<div id="panel">
  <h1>3D Home Viewer</h1>
  <div class="lbl">Cutaway / Floors</div>
  <div class="row">
    <button class="btn active" id="view-full">Full Home</button>
    <button class="btn" id="view-noroof">No Roof</button>
    <button class="btn" id="view-gf">Ground Floor</button>
  </div>
  <div class="lbl">Camera</div>
  <div class="row">
    <button class="btn" id="cam-iso">Isometric</button>
    <button class="btn" id="cam-front">Front</button>
    <button class="btn" id="cam-top">Top Plan</button>
  </div>
  <div class="lbl">Render</div>
  <div class="row">
    <button class="btn" id="toggle-wire">Wireframe</button>
    <button class="btn" id="toggle-rot">Auto-Rotate</button>
  </div>
  <div class="lbl">Components</div>
  <div id="layers"></div>
  <div id="stats">Loading 3D model...</div>
</div>
<canvas id="c"></canvas>
<script type="module">
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";

const GLB_B64 = "__GLB_B64__";
const STATS = __STATS_JSON__;

const canvas = document.getElementById("c");
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.setSize(window.innerWidth, window.innerHeight);
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;

const scene = new THREE.Scene();
scene.background = new THREE.Color(0xe6eff6);

const camera = new THREE.PerspectiveCamera(45, window.innerWidth / window.innerHeight, 0.05, 500);
camera.position.set(18, 16, 20);

const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;

scene.add(new THREE.HemisphereLight(0xfffcf5, 0x9aa894, 1.05));
const sun = new THREE.DirectionalLight(0xfff6e8, 1.55);
sun.position.set(20, 32, 18);
sun.castShadow = true;
sun.shadow.mapSize.set(2048, 2048);
scene.add(sun);

const bin = Uint8Array.from(atob(GLB_B64), c => c.charCodeAt(0));
const loader = new GLTFLoader();
let rootGroup = null;
const checkboxes = {};
let wireframe = false;

function setCutaway(mode) {
  if (!rootGroup) return;
  document.querySelectorAll("#view-full,#view-noroof,#view-gf").forEach(b => b.classList.remove("active"));
  document.getElementById(mode === "full" ? "view-full" : mode === "noroof" ? "view-noroof" : "view-gf").classList.add("active");
  rootGroup.traverse((obj) => {
    if (!obj.isMesh) return;
    const n = (obj.name || "").toLowerCase();
    let vis = true;
    if (mode === "noroof" && n.includes("roof")) vis = false;
    if (mode === "gf" && (n.includes("roof") || n.includes("floor_1"))) vis = false;
    obj.visible = vis;
    if (checkboxes[obj.name]) checkboxes[obj.name].checked = vis;
  });
}

loader.parse(bin.buffer, "", (gltf) => {
  rootGroup = gltf.scene;
  scene.add(rootGroup);

  const box = new THREE.Box3().setFromObject(rootGroup);
  const center = box.getCenter(new THREE.Vector3());
  const size = box.getSize(new THREE.Vector3());
  const maxDim = Math.max(size.x, size.y, size.z, 1);
  controls.target.copy(center);
  camera.position.set(center.x + maxDim * 0.78, center.y + maxDim * 0.65, center.z + maxDim * 0.88);
  controls.update();

  const layersDiv = document.getElementById("layers");
  rootGroup.traverse((obj) => {
    if (obj.isMesh) {
      obj.castShadow = true;
      obj.receiveShadow = true;
      const lbl = document.createElement("label");
      const cb = document.createElement("input");
      cb.type = "checkbox";
      cb.checked = true;
      cb.onchange = () => { obj.visible = cb.checked; };
      checkboxes[obj.name] = cb;
      lbl.appendChild(cb);
      lbl.append(" " + (obj.name || "mesh"));
      layersDiv.appendChild(lbl);
    }
  });

  document.getElementById("stats").innerHTML =
    `Vertices: <b>${STATS.total_vertices.toLocaleString()}</b> &nbsp;|&nbsp; Faces: <b>${STATS.total_faces.toLocaleString()}</b>`;

  document.getElementById("view-full").onclick = () => setCutaway("full");
  document.getElementById("view-noroof").onclick = () => setCutaway("noroof");
  document.getElementById("view-gf").onclick = () => setCutaway("gf");
  document.getElementById("cam-iso").onclick = () => {
    camera.position.set(center.x + maxDim * 0.78, center.y + maxDim * 0.65, center.z + maxDim * 0.88);
    controls.target.copy(center);
  };
  document.getElementById("cam-front").onclick = () => {
    camera.position.set(center.x, center.y + maxDim * 0.25, center.z + maxDim * 1.15);
    controls.target.copy(center);
  };
  document.getElementById("cam-top").onclick = () => {
    camera.position.set(center.x, center.y + maxDim * 1.35, center.z + 0.01);
    controls.target.copy(center);
  };
});

document.getElementById("toggle-wire").onclick = (e) => {
  wireframe = !wireframe;
  e.target.classList.toggle("active", wireframe);
  if (rootGroup) rootGroup.traverse(o => { if (o.isMesh && o.material) o.material.wireframe = wireframe; });
};

document.getElementById("toggle-rot").onclick = (e) => {
  controls.autoRotate = !controls.autoRotate;
  e.target.classList.toggle("active", controls.autoRotate);
};

window.addEventListener("resize", () => {
  camera.aspect = window.innerWidth / window.innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(window.innerWidth, window.innerHeight);
});
(function animate() { requestAnimationFrame(animate); controls.update(); renderer.render(scene, camera); })();
</script>
</body>
</html>
"""


def generate_html_viewer(glb_path: str | Path, html_out: str | Path, stats: dict[str, Any]) -> Path:
    """Create a standalone interactive HTML Three.js viewer with embedded GLB."""
    glb_bytes = Path(glb_path).read_bytes()
    b64 = base64.b64encode(glb_bytes).decode("ascii")
    html = (
        HTML_TEMPLATE.replace("__GLB_B64__", b64)
        .replace("__STATS_JSON__", json.dumps(stats))
    )
    out = Path(html_out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    return out
