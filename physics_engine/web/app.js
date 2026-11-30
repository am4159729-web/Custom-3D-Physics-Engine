import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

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
const shapeSelect = document.getElementById("shape-select");
const sphereFields = document.getElementById("sphere-fields");
const boxFields = document.getElementById("box-fields");
const restitutionInput = document.getElementById("restitution");
const restitutionVal = document.getElementById("restitution-val");
const frictionInput = document.getElementById("friction");
const frictionVal = document.getElementById("friction-val");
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

function createBodyMesh(body) {
  let geometry;
  if (body.shape === "sphere") {
    geometry = new THREE.SphereGeometry(body.dims.radius, 32, 24);
  } else {
    geometry = new THREE.BoxGeometry(
      body.dims.width,
      body.dims.height,
      body.dims.depth
    );
  }

  const material = new THREE.MeshStandardMaterial({
    color: new THREE.Color(body.color),
    roughness: 0.42,
    metalness: 0.12,
  });

  const mesh = new THREE.Mesh(geometry, material);
  mesh.castShadow = true;
  mesh.receiveShadow = true;

  if (body.shape === "box") {
    const edges = new THREE.EdgesGeometry(geometry);
    const line = new THREE.LineSegments(
      edges,
      new THREE.LineBasicMaterial({ color: 0x0f172a, transparent: true, opacity: 0.45 })
    );
    mesh.add(line);
  } else {
    const ringGeo = new THREE.RingGeometry(
      body.dims.radius * 0.995,
      body.dims.radius * 1.005,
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

  scene.add(mesh);
  return mesh;
}

function disposeMesh(mesh) {
  scene.remove(mesh);
  mesh.traverse((child) => {
    if (child.geometry) child.geometry.dispose();
    if (child.material) child.material.dispose();
  });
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
    let mesh = bodyMeshes.get(b.id);
    if (!mesh) {
      mesh = createBodyMesh(b);
      bodyMeshes.set(b.id, mesh);
    }
    mesh.position.set(b.pos[0], b.pos[1], b.pos[2]);
    mesh.quaternion.set(b.quat[0], b.quat[1], b.quat[2], b.quat[3]);
  }

  for (const [id, mesh] of bodyMeshes.entries()) {
    if (!activeIds.has(id)) {
      disposeMesh(mesh);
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
  const isSphere = shapeSelect.value === "sphere";
  sphereFields.classList.toggle("hidden", !isSphere);
  boxFields.classList.toggle("hidden", isSphere);
});

restitutionInput.addEventListener("input", () => {
  restitutionVal.textContent = Number(restitutionInput.value).toFixed(2);
});

frictionInput.addEventListener("input", () => {
  frictionVal.textContent = Number(frictionInput.value).toFixed(2);
});

spawnForm.addEventListener("submit", (event) => {
  event.preventDefault();
  const shape = shapeSelect.value;
  const mass = Number(document.getElementById("mass").value);
  const friction = Number(frictionInput.value);

  const payload = {
    shape,
    mass,
    is_static: mass <= 0,
    color: document.getElementById("color").value,
    restitution: Number(restitutionInput.value),
    static_friction: friction,
    dynamic_friction: friction * 0.85,
    position: [
      Number(document.getElementById("pos-x").value),
      Number(document.getElementById("pos-y").value),
      Number(document.getElementById("pos-z").value),
    ],
    velocity: [
      Number(document.getElementById("vel-x").value),
      Number(document.getElementById("vel-y").value),
      Number(document.getElementById("vel-z").value),
    ],
    rotation: [0, 0, 0],
  };

  if (shape === "sphere") {
    payload.radius = Number(document.getElementById("radius").value);
  } else {
    payload.width = Number(document.getElementById("width").value);
    payload.height = Number(document.getElementById("height").value);
    payload.depth = Number(document.getElementById("depth").value);
  }

  postJson("/api/spawn", payload);
});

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
