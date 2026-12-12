import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

const DEG_TO_RAD = Math.PI / 180;

const viewport = document.getElementById("viewport");
const statFps = document.getElementById("stat-fps");
const statTime = document.getElementById("stat-time");
const statBodies = document.getElementById("stat-bodies");
const statContacts = document.getElementById("stat-contacts");
const btnToggle = document.getElementById("btn-toggle");
const btnStep = document.getElementById("btn-step");
const btnClear = document.getElementById("btn-clear");
const gravitySlider = document.getElementById("gravity-slider");
const gravityVal = document.getElementById("gravity-val");

const tabBasic = document.getElementById("tab-basic");
const tabBuilder = document.getElementById("tab-builder");
const basicSection = document.getElementById("basic-section");
const builderSection = document.getElementById("builder-section");
const btnSpawn = document.getElementById("btn-spawn");

const shapeSelect = document.getElementById("shape-select");
const sphereFields = document.getElementById("sphere-fields");
const boxFields = document.getElementById("box-fields");
const cylinderFields = document.getElementById("cylinder-fields");

const partShapeSelect = document.getElementById("part-shape");
const partBoxFields = document.getElementById("part-box-fields");
const partSphereFields = document.getElementById("part-sphere-fields");
const partCylFields = document.getElementById("part-cyl-fields");
const btnAddPart = document.getElementById("btn-add-part");
const btnClearParts = document.getElementById("btn-clear-parts");
const partsListEl = document.getElementById("parts-list");
const partsCountEl = document.getElementById("parts-count");

const restitutionInput = document.getElementById("restitution");
const restitutionVal = document.getElementById("restitution-val");
const frictionInput = document.getElementById("friction");
const frictionVal = document.getElementById("friction-val");
const posXInput = document.getElementById("pos-x");
const posYInput = document.getElementById("pos-y");
const posZInput = document.getElementById("pos-z");
const spawnForm = document.getElementById("spawn-form");

const scene = new THREE.Scene();
scene.background = new THREE.Color(0x0b1120);
scene.fog = new THREE.Fog(0x0b1120, 28, 70);

const camera = new THREE.PerspectiveCamera(
  50,
  viewport.clientWidth / viewport.clientHeight,
  0.1,
  150
);
camera.position.set(8, 6.5, 11);

const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setSize(viewport.clientWidth, viewport.clientHeight);
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
viewport.appendChild(renderer.domElement);

const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.dampingFactor = 0.07;
controls.target.set(0, 1.5, 0);
controls.update();

const hemiLight = new THREE.HemisphereLight(0xdbeafe, 0x1e293b, 0.85);
scene.add(hemiLight);

const dirLight = new THREE.DirectionalLight(0xffffff, 1.35);
dirLight.position.set(10, 18, 10);
dirLight.castShadow = true;
dirLight.shadow.mapSize.width = 2048;
dirLight.shadow.mapSize.height = 2048;
dirLight.shadow.camera.near = 1;
dirLight.shadow.camera.far = 50;
dirLight.shadow.camera.left = -16;
dirLight.shadow.camera.right = 16;
dirLight.shadow.camera.top = 16;
dirLight.shadow.camera.bottom = -16;
dirLight.shadow.bias = -0.0005;
scene.add(dirLight);

const groundGeo = new THREE.PlaneGeometry(80, 80);
const groundMat = new THREE.MeshStandardMaterial({
  color: 0x1e293b,
  roughness: 0.88,
  metalness: 0.08,
});
const groundMesh = new THREE.Mesh(groundGeo, groundMat);
groundMesh.rotation.x = -Math.PI / 2;
groundMesh.receiveShadow = true;
scene.add(groundMesh);

const grid = new THREE.GridHelper(40, 40, 0x38bdf8, 0x334155);
grid.position.y = 0.004;
scene.add(grid);

const bodyMeshes = new Map();
let activeMode = "basic";
let builderParts = [];
let previewGroup = null;

function createPrimitiveMesh(shapeType, dims, color, ghost = false) {
  let geometry;
  if (shapeType === "sphere") {
    geometry = new THREE.SphereGeometry(dims.radius, 28, 20);
  } else if (shapeType === "cylinder") {
    geometry = new THREE.CylinderGeometry(dims.radius, dims.radius, dims.height, 28);
  } else {
    geometry = new THREE.BoxGeometry(dims.width, dims.height, dims.depth);
  }

  const material = new THREE.MeshStandardMaterial({
    color: new THREE.Color(color),
    roughness: 0.42,
    metalness: 0.12,
    transparent: ghost,
    opacity: ghost ? 0.42 : 1.0,
    depthWrite: !ghost,
  });

  const mesh = new THREE.Mesh(geometry, material);
  mesh.castShadow = !ghost;
  mesh.receiveShadow = !ghost;

  if (!ghost) {
    if (shapeType === "box") {
      const edges = new THREE.EdgesGeometry(geometry);
      const line = new THREE.LineSegments(
        edges,
        new THREE.LineBasicMaterial({ color: 0x0f172a, transparent: true, opacity: 0.45 })
      );
      mesh.add(line);
    } else if (shapeType === "cylinder") {
      const edges = new THREE.EdgesGeometry(geometry, 25);
      const line = new THREE.LineSegments(
        edges,
        new THREE.LineBasicMaterial({ color: 0x0f172a, transparent: true, opacity: 0.45 })
      );
      mesh.add(line);

      const seamGeo = new THREE.BufferGeometry().setFromPoints([
        new THREE.Vector3(dims.radius * 1.005, -dims.height * 0.5, 0),
        new THREE.Vector3(dims.radius * 1.005, dims.height * 0.5, 0),
      ]);
      const seam = new THREE.Line(
        seamGeo,
        new THREE.LineBasicMaterial({ color: 0x0f172a, transparent: true, opacity: 0.5 })
      );
      mesh.add(seam);
    } else {
      const ringGeo = new THREE.RingGeometry(
        dims.radius * 0.995,
        dims.radius * 1.005,
        36
      );
      const ringMat = new THREE.MeshBasicMaterial({
        color: 0x0f172a,
        side: THREE.DoubleSide,
        transparent: true,
        opacity: 0.35,
      });
      const ring = new THREE.Mesh(ringGeo, ringMat);
      mesh.add(ring);
    }
  } else {
    const edges = new THREE.EdgesGeometry(geometry, 25);
    const wire = new THREE.LineSegments(
      edges,
      new THREE.LineBasicMaterial({ color: 0x38bdf8, transparent: true, opacity: 0.7 })
    );
    mesh.add(wire);
  }

  return mesh;
}

function createBodyObject(body) {
  if (body.shape === "compound" && Array.isArray(body.parts)) {
    const group = new THREE.Group();
    for (const p of body.parts) {
      const child = createPrimitiveMesh(p.shape, p.dims, p.color, false);
      child.position.set(p.pos[0], p.pos[1], p.pos[2]);
      child.quaternion.set(p.quat[0], p.quat[1], p.quat[2], p.quat[3]);
      group.add(child);
    }
    scene.add(group);
    return group;
  }

  const mesh = createPrimitiveMesh(body.shape, body.dims, body.color, false);
  scene.add(mesh);
  return mesh;
}

function disposeObject(obj) {
  scene.remove(obj);
  obj.traverse((child) => {
    if (child.geometry) child.geometry.dispose();
    if (child.material) child.material.dispose();
  });
}

function updatePreview() {
  if (previewGroup) {
    disposeObject(previewGroup);
    previewGroup = null;
  }

  if (activeMode !== "builder" || builderParts.length === 0) {
    return;
  }

  previewGroup = new THREE.Group();
  for (const p of builderParts) {
    const dims =
      p.shape === "sphere"
        ? { radius: p.radius }
        : p.shape === "cylinder"
        ? { radius: p.radius, height: p.height }
        : { width: p.width, height: p.height, depth: p.depth };

    const child = createPrimitiveMesh(p.shape, dims, p.color, true);
    child.position.set(p.position[0], p.position[1], p.position[2]);
    child.rotation.set(p.rotation[0], p.rotation[1], p.rotation[2]);
    previewGroup.add(child);
  }

  previewGroup.position.set(
    Number(posXInput.value) || 0,
    Number(posYInput.value) || 0,
    Number(posZInput.value) || 0
  );
  scene.add(previewGroup);
}

function renderPartsList() {
  partsCountEl.textContent = String(builderParts.length);
  partsListEl.innerHTML = "";

  if (builderParts.length === 0) {
    const note = document.createElement("div");
    note.className = "empty-note";
    note.textContent = "Add cubes, spheres, or cylinders above (or pick a template).";
    partsListEl.appendChild(note);
    updatePreview();
    return;
  }

  builderParts.forEach((p, idx) => {
    const row = document.createElement("div");
    row.className = "part-item";

    const info = document.createElement("div");
    info.className = "part-info";

    const swatch = document.createElement("span");
    swatch.className = "part-swatch";
    swatch.style.background = p.color;

    const text = document.createElement("span");
    text.className = "part-text";
    let desc = "";
    if (p.shape === "sphere") {
      desc = `Sphere r=${p.radius}`;
    } else if (p.shape === "cylinder") {
      desc = `Cyl r=${p.radius} h=${p.height}`;
    } else {
      desc = `Box ${p.width}x${p.height}x${p.depth}`;
    }
    text.textContent = `${desc} @ (${p.position.join(", ")})`;

    info.appendChild(swatch);
    info.appendChild(text);

    const removeBtn = document.createElement("button");
    removeBtn.type = "button";
    removeBtn.className = "part-remove";
    removeBtn.textContent = "×";
    removeBtn.addEventListener("click", () => {
      builderParts.splice(idx, 1);
      renderPartsList();
    });

    row.appendChild(info);
    row.appendChild(removeBtn);
    partsListEl.appendChild(row);
  });

  updatePreview();
}

function loadTemplate(name) {
  if (name === "hammer") {
    builderParts = [
      {
        shape: "cylinder",
        radius: 0.14,
        height: 2.0,
        position: [0, 0, 0],
        rotation: [0, 0, 0],
        mass: 0.8,
        color: "#d97706",
      },
      {
        shape: "box",
        width: 1.1,
        height: 0.5,
        depth: 0.5,
        position: [0, 1.0, 0],
        rotation: [0, 0, 0],
        mass: 3.2,
        color: "#64748b",
      },
    ];
  } else if (name === "barbell") {
    builderParts = [
      {
        shape: "cylinder",
        radius: 0.12,
        height: 2.2,
        position: [0, 0, 0],
        rotation: [0, 0, Math.PI / 2],
        mass: 1.0,
        color: "#94a3b8",
      },
      {
        shape: "cylinder",
        radius: 0.6,
        height: 0.28,
        position: [-1.05, 0, 0],
        rotation: [0, 0, Math.PI / 2],
        mass: 2.0,
        color: "#ef4444",
      },
      {
        shape: "cylinder",
        radius: 0.6,
        height: 0.28,
        position: [1.05, 0, 0],
        rotation: [0, 0, Math.PI / 2],
        mass: 2.0,
        color: "#ef4444",
      },
    ];
  } else if (name === "table") {
    builderParts = [
      {
        shape: "box",
        width: 2.4,
        height: 0.2,
        depth: 1.4,
        position: [0, 0.55, 0],
        rotation: [0, 0, 0],
        mass: 3.0,
        color: "#b45309",
      },
      {
        shape: "cylinder",
        radius: 0.12,
        height: 0.9,
        position: [-0.95, 0, -0.45],
        rotation: [0, 0, 0],
        mass: 0.75,
        color: "#78350f",
      },
      {
        shape: "cylinder",
        radius: 0.12,
        height: 0.9,
        position: [0.95, 0, -0.45],
        rotation: [0, 0, 0],
        mass: 0.75,
        color: "#78350f",
      },
      {
        shape: "cylinder",
        radius: 0.12,
        height: 0.9,
        position: [-0.95, 0, 0.45],
        rotation: [0, 0, 0],
        mass: 0.75,
        color: "#78350f",
      },
      {
        shape: "cylinder",
        radius: 0.12,
        height: 0.9,
        position: [0.95, 0, 0.45],
        rotation: [0, 0, 0],
        mass: 0.75,
        color: "#78350f",
      },
    ];
  }
  renderPartsList();
}

function setMode(mode) {
  activeMode = mode;
  const isBuilder = mode === "builder";
  tabBasic.classList.toggle("active", !isBuilder);
  tabBuilder.classList.toggle("active", isBuilder);
  basicSection.classList.toggle("hidden", isBuilder);
  builderSection.classList.toggle("hidden", !isBuilder);
  btnSpawn.textContent = isBuilder ? "Spawn Custom Shape" : "Spawn Object";
  updatePreview();
}

function syncState(snapshot) {
  statFps.textContent = Math.round(snapshot.fps);
  statTime.textContent = `${snapshot.time.toFixed(2)}s`;
  statBodies.textContent = snapshot.bodies.length;
  statContacts.textContent = snapshot.contacts;
  btnToggle.textContent = snapshot.running ? "Pause" : "Play";

  const activeIds = new Set();

  for (const b of snapshot.bodies) {
    activeIds.add(b.id);
    let obj = bodyMeshes.get(b.id);
    if (!obj) {
      obj = createBodyObject(b);
      bodyMeshes.set(b.id, obj);
    }
    obj.position.set(b.pos[0], b.pos[1], b.pos[2]);
    obj.quaternion.set(b.quat[0], b.quat[1], b.quat[2], b.quat[3]);
  }

  for (const [id, obj] of bodyMeshes.entries()) {
    if (!activeIds.has(id)) {
      disposeObject(obj);
      bodyMeshes.delete(id);
    }
  }
}

async function postJson(url, payload) {
  const res = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  return res.json();
}

tabBasic.addEventListener("click", () => setMode("basic"));
tabBuilder.addEventListener("click", () => setMode("builder"));

btnToggle.addEventListener("click", () => {
  postJson("/api/control", { action: "toggle" });
});

btnStep.addEventListener("click", () => {
  postJson("/api/control", { action: "step" });
});

btnClear.addEventListener("click", () => {
  postJson("/api/control", { action: "clear" });
});

document.querySelectorAll("[data-preset]").forEach((btn) => {
  btn.addEventListener("click", () => {
    postJson("/api/control", { action: "preset", name: btn.dataset.preset });
  });
});

document.querySelectorAll("[data-template]").forEach((btn) => {
  btn.addEventListener("click", () => {
    loadTemplate(btn.dataset.template);
  });
});

function updateGravity(gy) {
  gravitySlider.value = gy;
  gravityVal.textContent = Number(gy).toFixed(2);
  postJson("/api/control", { action: "gravity", gravity: [0, Number(gy), 0] });
}

gravitySlider.addEventListener("input", () => {
  updateGravity(gravitySlider.value);
});

document.querySelectorAll("[data-gravity]").forEach((btn) => {
  btn.addEventListener("click", () => {
    updateGravity(btn.dataset.gravity);
  });
});

shapeSelect.addEventListener("change", () => {
  const s = shapeSelect.value;
  sphereFields.classList.toggle("hidden", s !== "sphere");
  boxFields.classList.toggle("hidden", s !== "box");
  cylinderFields.classList.toggle("hidden", s !== "cylinder");
});

partShapeSelect.addEventListener("change", () => {
  const s = partShapeSelect.value;
  partBoxFields.classList.toggle("hidden", s !== "box");
  partSphereFields.classList.toggle("hidden", s !== "sphere");
  partCylFields.classList.toggle("hidden", s !== "cylinder");
});

btnAddPart.addEventListener("click", () => {
  const s = partShapeSelect.value;
  const part = {
    shape: s,
    color: document.getElementById("part-color").value,
    position: [
      Number(document.getElementById("part-x").value) || 0,
      Number(document.getElementById("part-y").value) || 0,
      Number(document.getElementById("part-z").value) || 0,
    ],
    rotation: [
      (Number(document.getElementById("part-rx").value) || 0) * DEG_TO_RAD,
      (Number(document.getElementById("part-ry").value) || 0) * DEG_TO_RAD,
      (Number(document.getElementById("part-rz").value) || 0) * DEG_TO_RAD,
    ],
    mass: Math.max(0.1, Number(document.getElementById("part-mass").value) || 1.0),
  };

  if (s === "sphere") {
    part.radius = Math.max(0.08, Number(document.getElementById("part-r").value) || 0.45);
  } else if (s === "cylinder") {
    part.radius = Math.max(0.08, Number(document.getElementById("part-cr").value) || 0.2);
    part.height = Math.max(0.08, Number(document.getElementById("part-ch").value) || 1.5);
  } else {
    part.width = Math.max(0.08, Number(document.getElementById("part-w").value) || 1.0);
    part.height = Math.max(0.08, Number(document.getElementById("part-h").value) || 0.5);
    part.depth = Math.max(0.08, Number(document.getElementById("part-d").value) || 0.5);
  }

  builderParts.push(part);
  renderPartsList();
});

btnClearParts.addEventListener("click", () => {
  builderParts = [];
  renderPartsList();
});

[posXInput, posYInput, posZInput].forEach((input) => {
  input.addEventListener("input", updatePreview);
});

restitutionInput.addEventListener("input", () => {
  restitutionVal.textContent = Number(restitutionInput.value).toFixed(2);
});

frictionInput.addEventListener("input", () => {
  frictionVal.textContent = Number(frictionInput.value).toFixed(2);
});

spawnForm.addEventListener("submit", (event) => {
  event.preventDefault();
  const mass = Number(document.getElementById("mass").value);
  const friction = Number(frictionInput.value);

  const payload = {
    mass,
    is_static: mass <= 0,
    restitution: Number(restitutionInput.value),
    static_friction: friction,
    dynamic_friction: friction * 0.85,
    position: [
      Number(posXInput.value) || 0,
      Number(posYInput.value) || 0,
      Number(posZInput.value) || 0,
    ],
    velocity: [
      Number(document.getElementById("vel-x").value) || 0,
      Number(document.getElementById("vel-y").value) || 0,
      Number(document.getElementById("vel-z").value) || 0,
    ],
    rotation: [0, 0, 0],
  };

  if (activeMode === "builder") {
    if (builderParts.length === 0) {
      return;
    }
    payload.shape = "compound";
    payload.parts = builderParts;
  } else {
    const shape = shapeSelect.value;
    payload.shape = shape;
    payload.color = document.getElementById("color").value;
    if (shape === "sphere") {
      payload.radius = Number(document.getElementById("radius").value);
    } else if (shape === "cylinder") {
      payload.radius = Number(document.getElementById("cyl-radius").value);
      payload.height = Number(document.getElementById("cyl-height").value);
    } else {
      payload.width = Number(document.getElementById("width").value);
      payload.height = Number(document.getElementById("height").value);
      payload.depth = Number(document.getElementById("depth").value);
    }
  }

  postJson("/api/spawn", payload);
});

renderPartsList();

const events = new EventSource("/api/stream");
events.onmessage = (event) => {
  syncState(JSON.parse(event.data));
};

window.addEventListener("resize", () => {
  camera.aspect = viewport.clientWidth / viewport.clientHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(viewport.clientWidth, viewport.clientHeight);
});

function animate() {
  requestAnimationFrame(animate);
  controls.update();
  renderer.render(scene, camera);
}

animate();
