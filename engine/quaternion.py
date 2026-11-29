from .math_utils import sqrt, sin, cos, acos, abs_val, clamp, EPSILON
from .vector3 import Vector3
from .matrix3 import Matrix3


class Quaternion:
    def __init__(self, w: float = 1.0, x: float = 0.0, y: float = 0.0, z: float = 0.0):
        self.w = float(w)
        self.x = float(x)
        self.y = float(y)
        self.z = float(z)

    def __repr__(self) -> str:
        return f"Quaternion({self.w}, {self.x}, {self.y}, {self.z})"

    def __str__(self) -> str:
        return f"({self.w:.3f}, {self.x:.3f}i, {self.y:.3f}j, {self.z:.3f}k)"

    def copy(self) -> 'Quaternion':
        return Quaternion(self.w, self.x, self.y, self.z)

    def __add__(self, other: 'Quaternion') -> 'Quaternion':
        return Quaternion(
            self.w + other.w,
            self.x + other.x,
            self.y + other.y,
            self.z + other.z
        )

    def __sub__(self, other: 'Quaternion') -> 'Quaternion':
        return Quaternion(
            self.w - other.w,
            self.x - other.x,
            self.y - other.y,
            self.z - other.z
        )

    def __neg__(self) -> 'Quaternion':
        return Quaternion(-self.w, -self.x, -self.y, -self.z)

    def __mul__(self, other: 'Quaternion | Vector3 | float | int') -> 'Quaternion | Vector3':
        if isinstance(other, Quaternion):
            return self.multiply_quaternion(other)
        if isinstance(other, Vector3):
            return self.rotate_vector(other)
        if isinstance(other, (int, float)):
            s = float(other)
            return Quaternion(self.w * s, self.x * s, self.y * s, self.z * s)
        raise TypeError("Unsupported multiplication type for Quaternion")

    def __rmul__(self, scalar: float | int) -> 'Quaternion':
        s = float(scalar)
        return Quaternion(self.w * s, self.x * s, self.y * s, self.z * s)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Quaternion):
            return False
        return (
            abs_val(self.w - other.w) < EPSILON
            and abs_val(self.x - other.x) < EPSILON
            and abs_val(self.y - other.y) < EPSILON
            and abs_val(self.z - other.z) < EPSILON
        )

    def multiply_quaternion(self, other: 'Quaternion') -> 'Quaternion':
        w1, x1, y1, z1 = self.w, self.x, self.y, self.z
        w2, x2, y2, z2 = other.w, other.x, other.y, other.z
        return Quaternion(
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2
        )

    def dot(self, other: 'Quaternion') -> float:
        return (
            self.w * other.w
            + self.x * other.x
            + self.y * other.y
            + self.z * other.z
        )

    def length_squared(self) -> float:
        return self.w * self.w + self.x * self.x + self.y * self.y + self.z * self.z

    def length(self) -> float:
        return sqrt(self.length_squared())

    def normalized(self) -> 'Quaternion':
        mag = self.length()
        if mag < EPSILON:
            return Quaternion.identity()
        inv_mag = 1.0 / mag
        return Quaternion(
            self.w * inv_mag,
            self.x * inv_mag,
            self.y * inv_mag,
            self.z * inv_mag
        )

    def conjugate(self) -> 'Quaternion':
        return Quaternion(self.w, -self.x, -self.y, -self.z)

    def inverse(self) -> 'Quaternion':
        lsq = self.length_squared()
        if lsq < EPSILON:
            return Quaternion.identity()
        inv_lsq = 1.0 / lsq
        return Quaternion(
            self.w * inv_lsq,
            -self.x * inv_lsq,
            -self.y * inv_lsq,
            -self.z * inv_lsq
        )

    def rotate_vector(self, v: Vector3) -> Vector3:
        q = self.normalized()
        qv = Vector3(q.x, q.y, q.z)
        t = qv.cross(v) * 2.0
        return v + (t * q.w) + qv.cross(t)

    def integrate(self, angular_velocity: Vector3, dt: float) -> 'Quaternion':
        spin = Quaternion(0.0, angular_velocity.x, angular_velocity.y, angular_velocity.z)
        dq = spin.multiply_quaternion(self) * (0.5 * dt)
        return (self + dq).normalized()

    def to_matrix3(self) -> Matrix3:
        q = self.normalized()
        w, x, y, z = q.w, q.x, q.y, q.z

        xx, yy, zz = x * x, y * y, z * z
        xy, xz, yz = x * y, x * z, y * z
        wx, wy, wz = w * x, w * y, w * z

        return Matrix3(
            1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz),       2.0 * (xz + wy),
            2.0 * (xy + wz),       1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx),
            2.0 * (xz - wy),       2.0 * (yz + wx),       1.0 - 2.0 * (xx + yy)
        )

    def to_axis_angle(self) -> tuple[Vector3, float]:
        q = self.normalized()
        if q.w < 0.0:
            q = -q
        angle = 2.0 * acos(clamp(q.w, -1.0, 1.0))
        s = sqrt(1.0 - q.w * q.w)
        if s < EPSILON:
            return (Vector3(1.0, 0.0, 0.0), 0.0)
        return (Vector3(q.x / s, q.y / s, q.z / s), angle)

    @staticmethod
    def identity() -> 'Quaternion':
        return Quaternion(1.0, 0.0, 0.0, 0.0)

    @staticmethod
    def from_axis_angle(axis: Vector3, angle: float) -> 'Quaternion':
        u = axis.normalized()
        if u.length_squared() < EPSILON:
            return Quaternion.identity()
        half = 0.5 * angle
        s = sin(half)
        return Quaternion(cos(half), u.x * s, u.y * s, u.z * s)

    @staticmethod
    def from_euler(pitch_x: float, yaw_y: float, roll_z: float) -> 'Quaternion':
        qy = Quaternion.from_axis_angle(Vector3.up(), yaw_y)
        qx = Quaternion.from_axis_angle(Vector3.right(), pitch_x)
        qz = Quaternion.from_axis_angle(Vector3.forward(), roll_z)
        return (qy * qx * qz).normalized()

    @staticmethod
    def from_matrix3(m: Matrix3) -> 'Quaternion':
        d = m.data
        m00, m01, m02 = d[0], d[1], d[2]
        m10, m11, m12 = d[3], d[4], d[5]
        m20, m21, m22 = d[6], d[7], d[8]

        trace = m00 + m11 + m22
        if trace > 0.0:
            s = 2.0 * sqrt(trace + 1.0)
            w = 0.25 * s
            x = (m21 - m12) / s
            y = (m02 - m20) / s
            z = (m10 - m01) / s
        elif m00 > m11 and m00 > m22:
            s = 2.0 * sqrt(1.0 + m00 - m11 - m22)
            w = (m21 - m12) / s
            x = 0.25 * s
            y = (m01 + m10) / s
            z = (m02 + m20) / s
        elif m11 > m22:
            s = 2.0 * sqrt(1.0 + m11 - m00 - m22)
            w = (m02 - m20) / s
            x = (m01 + m10) / s
            y = 0.25 * s
            z = (m12 + m21) / s
        else:
            s = 2.0 * sqrt(1.0 + m22 - m00 - m11)
            w = (m10 - m01) / s
            x = (m02 + m20) / s
            y = (m12 + m21) / s
            z = 0.25 * s

        return Quaternion(w, x, y, z).normalized()

    @staticmethod
    def nlerp(a: 'Quaternion', b: 'Quaternion', t: float) -> 'Quaternion':
        qa = a.normalized()
        qb = b.normalized()
        if qa.dot(qb) < 0.0:
            qb = -qb
        return (qa * (1.0 - t) + qb * t).normalized()

    @staticmethod
    def slerp(a: 'Quaternion', b: 'Quaternion', t: float) -> 'Quaternion':
        qa = a.normalized()
        qb = b.normalized()
        dot_val = qa.dot(qb)

        if dot_val < 0.0:
            qb = -qb
            dot_val = -dot_val

        if dot_val > 0.9995:
            return (qa * (1.0 - t) + qb * t).normalized()

        theta = acos(clamp(dot_val, -1.0, 1.0))
        sin_theta = sin(theta)
        w1 = sin((1.0 - t) * theta) / sin_theta
        w2 = sin(t * theta) / sin_theta
        return (qa * w1 + qb * w2).normalized()
