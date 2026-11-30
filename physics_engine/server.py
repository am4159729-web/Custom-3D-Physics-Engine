import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

from engine import (
    Box,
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

        if shape_type == "sphere":
            radius = max(0.05, float(params.get("radius", 0.5)))
            shape = Sphere(radius=radius)
            dims = {"radius": radius}
        elif shape_type == "box":
            width = max(0.05, float(params.get("width", 1.0)))
            height = max(0.05, float(params.get("height", 1.0)))
            depth = max(0.05, float(params.get("depth", 1.0)))
            shape = Box.from_dimensions(width, height, depth)
            dims = {"width": width, "height": height, "depth": depth}
        else:
            raise ValueError(f"Unsupported shape: {shape_type}")

        body = RigidBody(
            shape=shape,
            mass=mass,
            position=Vector3(float(pos[0]), float(pos[1]), float(pos[2])),
            velocity=Vector3(float(vel[0]), float(vel[1]), float(vel[2])),
            orientation=Quaternion.from_euler(float(rot[0]), float(rot[1]), float(rot[2])),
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
            for i in range(8):
                is_ball = i % 2 == 0
                x = (i % 4 - 1.5) * 1.6
                z = (i // 4 - 0.5) * 1.6
                y = 3.0 + i * 1.1
                self.spawn_body({
                    "shape": "sphere" if is_ball else "box",
                    "radius": 0.45 + (i % 3) * 0.15,
                    "width": 0.9,
                    "height": 0.9,
                    "depth": 0.9,
                    "mass": 1.5 + (i % 3),
                    "position": [x, y, z],
                    "rotation": [0.2 * i, 0.1 * i, 0.3 * i],
                    "restitution": 0.65 if is_ball else 0.25,
                    "color": palette[i % len(palette)],
                })
        else:
            self.spawn_body({
                "shape": "sphere",
                "radius": 0.6,
                "mass": 1.5,
                "position": [-1.2, 5.0, 0.0],
                "restitution": 0.78,
                "color": "#38bdf8",
            })
            self.spawn_body({
                "shape": "box",
                "width": 1.2,
                "height": 1.2,
                "depth": 1.2,
                "mass": 2.5,
                "position": [1.4, 3.5, 0.0],
                "rotation": [0.25, 0.1, 0.35],
                "restitution": 0.25,
                "color": "#f97316",
            })

    def set_gravity(self, gx: float, gy: float, gz: float) -> None:
        with self.lock:
            self.world.set_gravity(Vector3(gx, gy, gz))

    def step_once(self) -> None:
        with self.lock:
            self.world.step(self.dt)

    def _serialize_entry(self, entry: dict) -> dict:
        b = entry["body"]
        return {
            "id": entry["id"],
            "shape": entry["shape"],
            "dims": entry["dims"],
            "color": entry["color"],
            "is_static": entry["is_static"],
            "pos": [b.position.x, b.position.y, b.position.z],
            "quat": [b.orientation.x, b.orientation.y, b.orientation.z, b.orientation.w],
        }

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
