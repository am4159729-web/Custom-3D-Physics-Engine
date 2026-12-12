from .math_utils import PI, INF, EPSILON, abs_val, sqrt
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


class Cylinder(Shape):
    shape_type: str = "cylinder"

    def __init__(self, radius: float = 0.5, height: float = 1.0):
        if radius <= 0.0 or height <= 0.0:
            raise ValueError("Cylinder radius and height must be positive")
        self.radius = float(radius)
        self.height = float(height)
        self.half_height = self.height * 0.5

    def __repr__(self) -> str:
        return f"Cylinder(r={self.radius}, h={self.height})"

    def get_world_axis(self, orientation: Quaternion) -> Vector3:
        return orientation.rotate_vector(Vector3.up()).normalized()

    def compute_inertia(self, mass: float) -> Matrix3:
        if mass <= 0.0:
            return Matrix3.zero()
        r2 = self.radius * self.radius
        h2 = self.height * self.height
        ixz = (mass / 12.0) * (3.0 * r2 + h2)
        iy = 0.5 * mass * r2
        return Matrix3.from_diagonal(ixz, iy, ixz)

    def compute_aabb(self, position: Vector3, orientation: Quaternion) -> AABB:
        axis = self.get_world_axis(orientation)
        hh = self.half_height
        r = self.radius
        sx = 1.0 - axis.x * axis.x
        sy = 1.0 - axis.y * axis.y
        sz = 1.0 - axis.z * axis.z
        ex = hh * abs_val(axis.x) + r * (sqrt(sx) if sx > 0.0 else 0.0)
        ey = hh * abs_val(axis.y) + r * (sqrt(sy) if sy > 0.0 else 0.0)
        ez = hh * abs_val(axis.z) + r * (sqrt(sz) if sz > 0.0 else 0.0)
        ext = Vector3(ex, ey, ez)
        return AABB(position - ext, position + ext)

    def volume(self) -> float:
        return PI * self.radius * self.radius * self.height


class CompoundPart:
    def __init__(
        self,
        shape: Shape,
        position: Vector3 = None,
        orientation: Quaternion = None,
        mass: float = None
    ):
        if shape.shape_type == "plane":
            raise ValueError("Plane cannot be added to a CompoundShape")
        self.shape = shape
        self.position = Vector3(0.0, 0.0, 0.0) if position is None else position.copy()
        self.orientation = (
            Quaternion.from_euler(0.0, 0.0, 0.0)
            if orientation is None
            else orientation.normalized()
        )
        self.mass = None if mass is None else float(mass)

    def __repr__(self) -> str:
        return f"CompoundPart({self.shape!r}, pos={self.position!r})"


class CompoundShape(Shape):
    shape_type: str = "compound"

    def __init__(self, parts: list[CompoundPart], recenter: bool = True):
        if not parts:
            raise ValueError("CompoundShape requires at least one part")

        weights = []
        for part in parts:
            w = part.mass if (part.mass is not None and part.mass > 0.0) else part.shape.volume()
            weights.append(w if w > EPSILON else 1.0)

        total_weight = 0.0
        for w in weights:
            total_weight += w

        com = Vector3(0.0, 0.0, 0.0)
        for part, w in zip(parts, weights):
            com = com + part.position * (w / total_weight)

        self.parts: list[CompoundPart] = []
        for part in parts:
            shifted_pos = part.position - com if recenter else part.position.copy()
            self.parts.append(
                CompoundPart(
                    shape=part.shape,
                    position=shifted_pos,
                    orientation=part.orientation,
                    mass=part.mass
                )
            )

        self.center_of_mass_offset = com if recenter else Vector3(0.0, 0.0, 0.0)
        self._weights = weights
        self._total_weight = total_weight

    def __repr__(self) -> str:
        return f"CompoundShape(parts={len(self.parts)})"

    def compute_inertia(self, mass: float) -> Matrix3:
        if mass <= 0.0:
            return Matrix3.zero()

        m = [0.0] * 9
        for part, w in zip(self.parts, self._weights):
            pm = mass * (w / self._total_weight)
            il = part.shape.compute_inertia(pm).data
            r = part.orientation.to_matrix3().data

            t0 = r[0] * il[0] + r[1] * il[3] + r[2] * il[6]
            t1 = r[0] * il[1] + r[1] * il[4] + r[2] * il[7]
            t2 = r[0] * il[2] + r[1] * il[5] + r[2] * il[8]
            t3 = r[3] * il[0] + r[4] * il[3] + r[5] * il[6]
            t4 = r[3] * il[1] + r[4] * il[4] + r[5] * il[7]
            t5 = r[3] * il[2] + r[4] * il[5] + r[5] * il[8]
            t6 = r[6] * il[0] + r[7] * il[3] + r[8] * il[6]
            t7 = r[6] * il[1] + r[7] * il[4] + r[8] * il[7]
            t8 = r[6] * il[2] + r[7] * il[5] + r[8] * il[8]

            i00 = t0 * r[0] + t1 * r[1] + t2 * r[2]
            i01 = t0 * r[3] + t1 * r[4] + t2 * r[5]
            i02 = t0 * r[6] + t1 * r[7] + t2 * r[8]
            i10 = t3 * r[0] + t4 * r[1] + t5 * r[2]
            i11 = t3 * r[3] + t4 * r[4] + t5 * r[5]
            i12 = t3 * r[6] + t4 * r[7] + t5 * r[8]
            i20 = t6 * r[0] + t7 * r[1] + t8 * r[2]
            i21 = t6 * r[3] + t7 * r[4] + t8 * r[5]
            i22 = t6 * r[6] + t7 * r[7] + t8 * r[8]

            dx = part.position.x
            dy = part.position.y
            dz = part.position.z

            m[0] += i00 + pm * (dy * dy + dz * dz)
            m[1] += i01 - pm * dx * dy
            m[2] += i02 - pm * dx * dz
            m[3] += i10 - pm * dx * dy
            m[4] += i11 + pm * (dx * dx + dz * dz)
            m[5] += i12 - pm * dy * dz
            m[6] += i20 - pm * dx * dz
            m[7] += i21 - pm * dy * dz
            m[8] += i22 + pm * (dx * dx + dy * dy)

        return Matrix3(m)

    def compute_aabb(self, position: Vector3, orientation: Quaternion) -> AABB:
        merged = None
        for part in self.parts:
            world_pos = position + orientation.rotate_vector(part.position)
            world_ori = (orientation * part.orientation).normalized()
            aabb = part.shape.compute_aabb(world_pos, world_ori)
            merged = aabb if merged is None else merged.merge(aabb)
        return merged

    def volume(self) -> float:
        total = 0.0
        for part in self.parts:
            total += part.shape.volume()
        return total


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
