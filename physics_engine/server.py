import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

from engine import (
    Box,
    CompoundPart,
    CompoundShape,
    Cylinder,
    PhysicsWorld,
    Plane,
    Quaternion,
    RigidBody,
    Sphere,
    Vector3,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
WEB_DIR = os.path.join(BASE_DIR, "web")

MIME_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".json": "application/json; charset=utf-8",
}


class SimulationManager:
    def __init__(self):
        self.lock = threading.Lock()
        self.world = PhysicsWorld(gravity=Vector3(0.0, -9.81, 0.0), substeps=4)
        self.body_meta: list[dict] = []
        self.next_id = 1
        self.running = True
        self.dt = 1.0 / 60.0
        self.fps = 60.0
        self.stop_event = threading.Event()
        self.load_preset("default")

    def _add_ground(self) -> None:
        ground = RigidBody(
            shape=Plane(Vector3.up(), 0.0),
            is_static=True,
            restitution=0.5,
            static_friction=0.6,
            dynamic_friction=0.5,
        )
        self.world.add_body(ground)

    def _build_primitive(self, shape_type: str, params: dict):
        if shape_type == "sphere":
            radius = max(0.05, float(params.get("radius", 0.5)))
            return Sphere(radius=radius), {"radius": radius}
        if shape_type == "box":
            width = max(0.05, float(params.get("width", 1.0)))
            height = max(0.05, float(params.get("height", 1.0)))
            depth = max(0.05, float(params.get("depth", 1.0)))
            return Box.from_dimensions(width, height, depth), {
                "width": width,
                "height": height,
                "depth": depth,
            }
        if shape_type == "cylinder":
            radius = max(0.05, float(params.get("radius", 0.5)))
            height = max(0.05, float(params.get("height", 1.2)))
            return Cylinder(radius=radius, height=height), {
                "radius": radius,
                "height": height,
            }
        raise ValueError(f"Unsupported shape: {shape_type}")

    def spawn_body(self, params: dict) -> dict:
        shape_type = str(params.get("shape", "sphere")).lower()
        mass = max(0.0, float(params.get("mass", 1.0)))
        is_static = bool(params.get("is_static", False)) or mass == 0.0
        restitution = float(params.get("restitution", 0.5))
        static_friction = float(params.get("static_friction", 0.5))
        dynamic_friction = float(params.get("dynamic_friction", 0.4))

        pos = params.get("position", [0.0, 5.0, 0.0])
        vel = params.get("velocity", [0.0, 0.0, 0.0])
        rot = params.get("rotation", [0.0, 0.0, 0.0])
        color = str(params.get("color", "#4f9cf9"))

        spawn_pos = Vector3(float(pos[0]), float(pos[1]), float(pos[2]))
        spawn_ori = Quaternion.from_euler(float(rot[0]), float(rot[1]), float(rot[2]))
        dims = {}
        parts_meta = None

        if shape_type == "compound":
            raw_parts = params.get("parts", [])
            if not raw_parts:
                raise ValueError("Compound shape requires at least one part")

            compound_parts = []
            raw_meta = []
            for p in raw_parts:
                p_type = str(p.get("shape", "box")).lower()
                p_shape, p_dims = self._build_primitive(p_type, p)
                p_pos_raw = p.get("position", [0.0, 0.0, 0.0])
                p_rot_raw = p.get("rotation", [0.0, 0.0, 0.0])
                p_mass_val = p.get("mass")
                p_mass = float(p_mass_val) if (p_mass_val is not None and float(p_mass_val) > 0.0) else None
                p_color = str(p.get("color", color))

                compound_parts.append(
                    CompoundPart(
                        shape=p_shape,
                        position=Vector3(float(p_pos_raw[0]), float(p_pos_raw[1]), float(p_pos_raw[2])),
                        orientation=Quaternion.from_euler(
                            float(p_rot_raw[0]),
                            float(p_rot_raw[1]),
                            float(p_rot_raw[2]),
                        ),
                        mass=p_mass,
                    )
                )
                raw_meta.append({
                    "shape": p_type,
                    "dims": p_dims,
                    "color": p_color,
                })

            shape = CompoundShape(compound_parts, recenter=True)
            spawn_pos = spawn_pos + spawn_ori.rotate_vector(shape.center_of_mass_offset)

            parts_meta = []
            for part, meta in zip(shape.parts, raw_meta):
                parts_meta.append({
                    "shape": meta["shape"],
                    "dims": meta["dims"],
                    "color": meta["color"],
                    "pos": [part.position.x, part.position.y, part.position.z],
                    "quat": [
                        part.orientation.x,
                        part.orientation.y,
                        part.orientation.z,
                        part.orientation.w,
                    ],
                })
        else:
            shape, dims = self._build_primitive(shape_type, params)

        body = RigidBody(
            shape=shape,
            mass=mass,
            position=spawn_pos,
            velocity=Vector3(float(vel[0]), float(vel[1]), float(vel[2])),
            orientation=spawn_ori,
            restitution=restitution,
            static_friction=static_friction,
            dynamic_friction=dynamic_friction,
            is_static=is_static,
        )

        with self.lock:
            self.world.add_body(body)
            entry = {
                "id": self.next_id,
                "body": body,
                "shape": shape_type,
                "dims": dims,
                "parts": parts_meta,
                "color": color,
                "is_static": body.is_static,
            }
            self.next_id += 1
            self.body_meta.append(entry)
            return self._serialize_entry(entry)

    def clear_bodies(self) -> None:
        with self.lock:
            self.world.clear()
            self.body_meta.clear()
            self._add_ground()

    def load_preset(self, name: str) -> None:
        self.clear_bodies()
        if name == "tower":
            colors = ["#ef4444", "#f97316", "#eab308", "#22c55e", "#3b82f6"]
            for i in range(5):
                self.spawn_body({
                    "shape": "box",
                    "width": 1.2,
                    "height": 1.0,
                    "depth": 1.2,
                    "mass": 2.0,
                    "position": [0.0, 0.55 + i * 1.05, 0.0],
                    "restitution": 0.1,
                    "color": colors[i % len(colors)],
                })
            self.spawn_body({
                "shape": "sphere",
                "radius": 0.6,
                "mass": 6.0,
                "position": [-6.0, 2.2, 0.1],
                "velocity": [11.0, 0.5, 0.0],
                "restitution": 0.5,
                "color": "#e2e8f0",
            })
        elif name == "rain":
            palette = ["#38bdf8", "#a78bfa", "#fb7185", "#34d399", "#fbbf24"]
            shapes = ["sphere", "box", "cylinder"]
            for i in range(9):
                st = shapes[i % 3]
                x = (i % 3 - 1.0) * 1.8
                z = (i // 3 - 1.0) * 1.8
                y = 2.8 + i * 1.0
                self.spawn_body({
                    "shape": st,
                    "radius": 0.45 + (i % 2) * 0.12,
                    "width": 0.9,
                    "height": 1.0,
                    "depth": 0.9,
                    "mass": 1.5 + (i % 3),
                    "position": [x, y, z],
                    "rotation": [0.2 * i, 0.1 * i, 0.3 * i],
                    "restitution": 0.6 if st == "sphere" else 0.25,
                    "color": palette[i % len(palette)],
                })
        elif name == "compound":
            self.spawn_body({
                "shape": "compound",
                "mass": 4.0,
                "position": [-2.2, 4.0, 0.0],
                "rotation": [0.2, 0.0, 0.45],
                "restitution": 0.25,
                "parts": [
                    {
                        "shape": "cylinder",
                        "radius": 0.14,
                        "height": 2.0,
                        "position": [0.0, 0.0, 0.0],
                        "mass": 0.8,
                        "color": "#d97706",
                    },
                    {
                        "shape": "box",
                        "width": 1.1,
                        "height": 0.5,
                        "depth": 0.5,
                        "position": [0.0, 1.0, 0.0],
                        "mass": 3.2,
                        "color": "#64748b",
                    },
                ],
            })
            self.spawn_body({
                "shape": "compound",
                "mass": 5.0,
                "position": [2.2, 3.0, 0.0],
                "rotation": [0.0, 0.3, 0.15],
                "restitution": 0.3,
                "parts": [
                    {
                        "shape": "cylinder",
                        "radius": 0.12,
                        "height": 2.2,
                        "position": [0.0, 0.0, 0.0],
                        "rotation": [0.0, 0.0, 1.5707963],
                        "mass": 1.0,
                        "color": "#94a3b8",
                    },
                    {
                        "shape": "cylinder",
                        "radius": 0.6,
                        "height": 0.28,
                        "position": [-1.05, 0.0, 0.0],
                        "rotation": [0.0, 0.0, 1.5707963],
                        "mass": 2.0,
                        "color": "#ef4444",
                    },
                    {
                        "shape": "cylinder",
                        "radius": 0.6,
                        "height": 0.28,
                        "position": [1.05, 0.0, 0.0],
                        "rotation": [0.0, 0.0, 1.5707963],
                        "mass": 2.0,
                        "color": "#ef4444",
                    },
                ],
            })
            self.spawn_body({
                "shape": "compound",
                "mass": 6.0,
                "position": [0.0, 1.5, -2.5],
                "restitution": 0.15,
                "parts": [
                    {
                        "shape": "box",
                        "width": 2.4,
                        "height": 0.2,
                        "depth": 1.4,
                        "position": [0.0, 0.55, 0.0],
                        "mass": 3.0,
                        "color": "#b45309",
                    },
                    {
                        "shape": "cylinder",
                        "radius": 0.12,
                        "height": 0.9,
                        "position": [-0.95, 0.0, -0.45],
                        "mass": 0.75,
                        "color": "#78350f",
                    },
                    {
                        "shape": "cylinder",
                        "radius": 0.12,
                        "height": 0.9,
                        "position": [0.95, 0.0, -0.45],
                        "mass": 0.75,
                        "color": "#78350f",
                    },
                    {
                        "shape": "cylinder",
                        "radius": 0.12,
                        "height": 0.9,
                        "position": [-0.95, 0.0, 0.45],
                        "mass": 0.75,
                        "color": "#78350f",
                    },
                    {
                        "shape": "cylinder",
                        "radius": 0.12,
                        "height": 0.9,
                        "position": [0.95, 0.0, 0.45],
                        "mass": 0.75,
                        "color": "#78350f",
                    },
                ],
            })
        else:
            self.spawn_body({
                "shape": "sphere",
                "radius": 0.6,
                "mass": 1.5,
                "position": [-1.8, 5.0, 0.0],
                "restitution": 0.78,
                "color": "#38bdf8",
            })
            self.spawn_body({
                "shape": "box",
                "width": 1.2,
                "height": 1.2,
                "depth": 1.2,
                "mass": 2.5,
                "position": [0.0, 3.5, 0.0],
                "rotation": [0.25, 0.1, 0.35],
                "restitution": 0.25,
                "color": "#f97316",
            })
            self.spawn_body({
                "shape": "cylinder",
                "radius": 0.55,
                "height": 1.4,
                "mass": 2.0,
                "position": [1.8, 4.0, 0.0],
                "rotation": [0.1, 0.0, 0.2],
                "restitution": 0.3,
                "color": "#34d399",
            })

    def set_gravity(self, gx: float, gy: float, gz: float) -> None:
        with self.lock:
            self.world.set_gravity(Vector3(gx, gy, gz))

    def step_once(self) -> None:
        with self.lock:
            self.world.step(self.dt)

    def _serialize_entry(self, entry: dict) -> dict:
        b = entry["body"]
        data = {
            "id": entry["id"],
            "shape": entry["shape"],
            "dims": entry["dims"],
            "color": entry["color"],
            "is_static": entry["is_static"],
            "pos": [b.position.x, b.position.y, b.position.z],
            "quat": [b.orientation.x, b.orientation.y, b.orientation.z, b.orientation.w],
        }
        if entry.get("parts") is not None:
            data["parts"] = entry["parts"]
        return data

    def get_snapshot(self) -> dict:
        with self.lock:
            return {
                "time": self.world.time,
                "running": self.running,
                "fps": self.fps,
                "contacts": len(self.world.contacts),
                "gravity": [
                    self.world.gravity.x,
                    self.world.gravity.y,
                    self.world.gravity.z,
                ],
                "bodies": [self._serialize_entry(e) for e in self.body_meta],
            }

    def run_loop(self) -> None:
        while not self.stop_event.is_set():
            start = time.perf_counter()
            if self.running:
                with self.lock:
                    self.world.step(self.dt)
            elapsed = time.perf_counter() - start
            sleep_time = self.dt - elapsed
            if sleep_time > 0.0:
                time.sleep(sleep_time)
            total = time.perf_counter() - start
            if total > 0.0:
                self.fps = 0.9 * self.fps + 0.1 * (1.0 / total)


sim = SimulationManager()


class PhysicsHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args) -> None:
        return

    def _send_json(self, data: dict, status: int = 200) -> None:
        payload = json.dumps(data).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def _read_json(self) -> dict:
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length) if length > 0 else b"{}"
        return json.loads(raw.decode("utf-8"))

    def do_GET(self) -> None:
        path = urlparse(self.path).path

        if path == "/api/state":
            self._send_json(sim.get_snapshot())
            return

        if path == "/api/stream":
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "keep-alive")
            self.end_headers()
            try:
                while not sim.stop_event.is_set():
                    data = json.dumps(sim.get_snapshot())
                    self.wfile.write(f"data: {data}\n\n".encode("utf-8"))
                    self.wfile.flush()
                    time.sleep(1.0 / 60.0)
            except (BrokenPipeError, ConnectionResetError, OSError):
                return

        rel_path = "index.html" if path == "/" else path.lstrip("/")
        full_path = os.path.normpath(os.path.join(WEB_DIR, rel_path))
        if not full_path.startswith(WEB_DIR) or not os.path.isfile(full_path):
            self.send_error(404, "Not Found")
            return

        _, ext = os.path.splitext(full_path)
        content_type = MIME_TYPES.get(ext, "application/octet-stream")
        with open(full_path, "rb") as f:
            content = f.read()

        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    def do_POST(self) -> None:
        path = urlparse(self.path).path
        try:
            body = self._read_json()
        except (ValueError, json.JSONDecodeError):
            self._send_json({"error": "Invalid JSON"}, status=400)
            return

        if path == "/api/spawn":
            try:
                created = sim.spawn_body(body)
                self._send_json({"ok": True, "body": created})
            except (ValueError, TypeError, KeyError, IndexError) as exc:
                self._send_json({"error": str(exc)}, status=400)
            return

        if path == "/api/control":
            action = body.get("action")
            if action == "play":
                sim.running = True
            elif action == "pause":
                sim.running = False
            elif action == "toggle":
                sim.running = not sim.running
            elif action == "step":
                sim.running = False
                sim.step_once()
            elif action == "clear":
                sim.clear_bodies()
            elif action == "preset":
                sim.load_preset(str(body.get("name", "default")))
            elif action == "gravity":
                g = body.get("gravity", [0.0, -9.81, 0.0])
                sim.set_gravity(float(g[0]), float(g[1]), float(g[2]))
            else:
                self._send_json({"error": "Unknown action"}, status=400)
                return

            self._send_json({"ok": True, "state": sim.get_snapshot()})
            return

        self.send_error(404, "Not Found")


def main() -> None:
    sim_thread = threading.Thread(target=sim.run_loop, daemon=True)
    sim_thread.start()

    server = ThreadingHTTPServer(("127.0.0.1", 8000), PhysicsHandler)
    print("3D Physics Sandbox running at http://127.0.0.1:8000")
    print("Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        sim.stop_event.set()
        server.server_close()


if __name__ == "__main__":
    main()
