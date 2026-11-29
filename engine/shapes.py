from .math_utils import PI, INF, EPSILON, abs_val
from .vector3 import Vector3
from .matrix3 import Matrix3
from .quaternion import Quaternion


class AABB:
    def __init__(self, min_point: Vector3, max_point: Vector3):
        self.min_point = min_point.copy()
        self.max_point = max_point.copy()

    def __repr__(self) -> str:
        return f"AABB({self.min_point!r}, {self.max_point!r})"

    def overlaps(self, other: 'AABB') -> bool:
        return (
            self.min_point.x <= other.max_point.x and self.max_point.x >= other.min_point.x
            and self.min_point.y <= other.max_point.y and self.max_point.y >= other.min_point.y
            and self.min_point.z <= other.max_point.z and self.max_point.z >= other.min_point.z
        )

    def contains_point(self, point: Vector3) -> bool:
        return (
            self.min_point.x <= point.x <= self.max_point.x
            and self.min_point.y <= point.y <= self.max_point.y
            and self.min_point.z <= point.z <= self.max_point.z
        )

    def center(self) -> Vector3:
        return (self.min_point + self.max_point) * 0.5

    def half_extents(self) -> Vector3:
        return (self.max_point - self.min_point) * 0.5

    def expand(self, margin: float) -> 'AABB':
        m = Vector3(margin, margin, margin)
        return AABB(self.min_point - m, self.max_point + m)

    def merge(self, other: 'AABB') -> 'AABB':
        return AABB(
            Vector3(
                self.min_point.x if self.min_point.x < other.min_point.x else other.min_point.x,
                self.min_point.y if self.min_point.y < other.min_point.y else other.min_point.y,
                self.min_point.z if self.min_point.z < other.min_point.z else other.min_point.z
            ),
            Vector3(
                self.max_point.x if self.max_point.x > other.max_point.x else other.max_point.x,
                self.max_point.y if self.max_point.y > other.max_point.y else other.max_point.y,
                self.max_point.z if self.max_point.z > other.max_point.z else other.max_point.z
            )
        )


class Shape:
    shape_type: str = "base"

    def compute_inertia(self, mass: float) -> Matrix3:
        raise NotImplementedError

    def compute_aabb(self, position: Vector3, orientation: Quaternion) -> AABB:
        raise NotImplementedError

    def volume(self) -> float:
        raise NotImplementedError


class Sphere(Shape):
    shape_type: str = "sphere"

    def __init__(self, radius: float = 1.0):
        if radius <= 0.0:
            raise ValueError("Sphere radius must be positive")
        self.radius = float(radius)

    def __repr__(self) -> str:
        return f"Sphere({self.radius})"

    def compute_inertia(self, mass: float) -> Matrix3:
        if mass <= 0.0:
            return Matrix3.zero()
        i = 0.4 * mass * self.radius * self.radius
        return Matrix3.from_diagonal(i, i, i)

    def compute_aabb(self, position: Vector3, orientation: Quaternion) -> AABB:
        r = Vector3(self.radius, self.radius, self.radius)
        return AABB(position - r, position + r)

    def volume(self) -> float:
        return (4.0 / 3.0) * PI * self.radius * self.radius * self.radius


class Box(Shape):
    shape_type: str = "box"

    def __init__(self, half_extents: Vector3):
        if half_extents.x <= 0.0 or half_extents.y <= 0.0 or half_extents.z <= 0.0:
            raise ValueError("Box half extents must be positive")
        self.half_extents = half_extents.copy()

    def __repr__(self) -> str:
        return f"Box({self.half_extents!r})"

    @staticmethod
    def from_dimensions(width: float, height: float, depth: float) -> 'Box':
        return Box(Vector3(width * 0.5, height * 0.5, depth * 0.5))

    def compute_inertia(self, mass: float) -> Matrix3:
        if mass <= 0.0:
            return Matrix3.zero()
        hx, hy, hz = self.half_extents.x, self.half_extents.y, self.half_extents.z
        ix = (mass / 3.0) * (hy * hy + hz * hz)
        iy = (mass / 3.0) * (hx * hx + hz * hz)
        iz = (mass / 3.0) * (hx * hx + hy * hy)
        return Matrix3.from_diagonal(ix, iy, iz)

    def compute_aabb(self, position: Vector3, orientation: Quaternion) -> AABB:
        d = orientation.to_matrix3().data
        hx, hy, hz = self.half_extents.x, self.half_extents.y, self.half_extents.z
        ex = abs_val(d[0]) * hx + abs_val(d[1]) * hy + abs_val(d[2]) * hz
        ey = abs_val(d[3]) * hx + abs_val(d[4]) * hy + abs_val(d[5]) * hz
        ez = abs_val(d[6]) * hx + abs_val(d[7]) * hy + abs_val(d[8]) * hz
        ext = Vector3(ex, ey, ez)
        return AABB(position - ext, position + ext)

    def get_world_axes(self, orientation: Quaternion) -> list[Vector3]:
        d = orientation.to_matrix3().data
        return [
            Vector3(d[0], d[3], d[6]),
            Vector3(d[1], d[4], d[7]),
            Vector3(d[2], d[5], d[8])
        ]

    def get_world_vertices(self, position: Vector3, orientation: Quaternion) -> list[Vector3]:
        hx, hy, hz = self.half_extents.x, self.half_extents.y, self.half_extents.z
        local_vertices = [
            Vector3(-hx, -hy, -hz),
            Vector3( hx, -hy, -hz),
            Vector3(-hx,  hy, -hz),
            Vector3( hx,  hy, -hz),
            Vector3(-hx, -hy,  hz),
            Vector3( hx, -hy,  hz),
            Vector3(-hx,  hy,  hz),
            Vector3( hx,  hy,  hz)
        ]
        return [position + orientation.rotate_vector(v) for v in local_vertices]

    def volume(self) -> float:
        return 8.0 * self.half_extents.x * self.half_extents.y * self.half_extents.z


class Plane(Shape):
    shape_type: str = "plane"

    def __init__(self, normal: Vector3 = None, distance: float = 0.0):
        n = Vector3.up() if normal is None else normal.normalized()
        if n.length_squared() < EPSILON:
            n = Vector3.up()
        self.normal = n
        self.distance = float(distance)

    def __repr__(self) -> str:
        return f"Plane({self.normal!r}, {self.distance})"

    def compute_inertia(self, mass: float) -> Matrix3:
        return Matrix3.zero()

    def compute_aabb(self, position: Vector3, orientation: Quaternion) -> AABB:
        return AABB(Vector3(-INF, -INF, -INF), Vector3(INF, INF, INF))

    def volume(self) -> float:
        return INF
