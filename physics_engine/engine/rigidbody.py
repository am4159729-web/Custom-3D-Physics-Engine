from .math_utils import clamp, EPSILON
from .vector3 import Vector3
from .matrix3 import Matrix3
from .quaternion import Quaternion
from .shapes import Shape, Plane, AABB


class RigidBody:
    def __init__(
        self,
        shape: Shape,
        mass: float = 1.0,
        position: Vector3 = None,
        velocity: Vector3 = None,
        orientation: Quaternion = None,
        angular_velocity: Vector3 = None,
        restitution: float = 0.5,
        static_friction: float = 0.5,
        dynamic_friction: float = 0.4,
        linear_damping: float = 0.01,
        angular_damping: float = 0.01,
        is_static: bool = False
    ):
        self.shape = shape
        self.position = Vector3.zero() if position is None else position.copy()
        self.velocity = Vector3.zero() if velocity is None else velocity.copy()
        self.orientation = Quaternion.identity() if orientation is None else orientation.normalized()
        self.angular_velocity = Vector3.zero() if angular_velocity is None else angular_velocity.copy()

        self.force = Vector3.zero()
        self.torque = Vector3.zero()

        self.restitution = clamp(float(restitution), 0.0, 1.0)
        self.static_friction = clamp(float(static_friction), 0.0, 10.0)
        self.dynamic_friction = clamp(float(dynamic_friction), 0.0, 10.0)
        self.linear_damping = clamp(float(linear_damping), 0.0, 100.0)
        self.angular_damping = clamp(float(angular_damping), 0.0, 100.0)

        self.mass = 0.0
        self.inv_mass = 0.0
        self.inertia_local = Matrix3.zero()
        self.inv_inertia_local = Matrix3.zero()
        self.inv_inertia_world = Matrix3.zero()
        self.is_static = False

        if is_static or isinstance(shape, Plane) or mass <= EPSILON:
            self.set_static()
        else:
            self.set_mass(mass)

    def __repr__(self) -> str:
        return f"RigidBody(shape={self.shape!r}, pos={self.position!r}, mass={self.mass})"

    def set_static(self) -> None:
        self.is_static = True
        self.mass = 0.0
        self.inv_mass = 0.0
        self.inertia_local = Matrix3.zero()
        self.inv_inertia_local = Matrix3.zero()
        self.inv_inertia_world = Matrix3.zero()
        self.velocity = Vector3.zero()
        self.angular_velocity = Vector3.zero()
        self.clear_forces()

    def set_mass(self, mass: float) -> None:
        if mass <= EPSILON or isinstance(self.shape, Plane):
            self.set_static()
            return
        self.is_static = False
        self.mass = float(mass)
        self.inv_mass = 1.0 / self.mass
        self.inertia_local = self.shape.compute_inertia(self.mass)
        self.inv_inertia_local = self.inertia_local.inverse()
        self.update_inertia_world()

    def update_inertia_world(self) -> None:
        if self.is_static:
            self.inv_inertia_world = Matrix3.zero()
            return
        rot = self.orientation.to_matrix3()
        self.inv_inertia_world = rot * self.inv_inertia_local * rot.transpose()

    def get_aabb(self) -> AABB:
        return self.shape.compute_aabb(self.position, self.orientation)

    def local_to_world(self, local_point: Vector3) -> Vector3:
        return self.position + self.orientation.rotate_vector(local_point)

    def world_to_local(self, world_point: Vector3) -> Vector3:
        return self.orientation.conjugate().rotate_vector(world_point - self.position)

    def get_velocity_at_point(self, world_point: Vector3) -> Vector3:
        r = world_point - self.position
        return self.velocity + self.angular_velocity.cross(r)

    def apply_force(self, force: Vector3) -> None:
        if self.is_static:
            return
        self.force = self.force + force

    def apply_force_at_point(self, force: Vector3, world_point: Vector3) -> None:
        if self.is_static:
            return
        self.force = self.force + force
        r = world_point - self.position
        self.torque = self.torque + r.cross(force)

    def apply_torque(self, torque: Vector3) -> None:
        if self.is_static:
            return
        self.torque = self.torque + torque

    def apply_impulse(self, impulse: Vector3, contact_vector: Vector3 = None) -> None:
        if self.is_static:
            return
        self.velocity = self.velocity + impulse * self.inv_mass
        if contact_vector is not None:
            angular_impulse = contact_vector.cross(impulse)
            self.angular_velocity = self.angular_velocity + (self.inv_inertia_world * angular_impulse)

    def apply_impulse_at_point(self, impulse: Vector3, world_point: Vector3) -> None:
        if self.is_static:
            return
        self.apply_impulse(impulse, world_point - self.position)

    def clear_forces(self) -> None:
        self.force = Vector3.zero()
        self.torque = Vector3.zero()

    def integrate_forces(self, dt: float) -> None:
        if self.is_static or dt <= 0.0:
            return
        self.velocity = self.velocity + (self.force * self.inv_mass) * dt
        angular_accel = self.inv_inertia_world * self.torque
        self.angular_velocity = self.angular_velocity + angular_accel * dt

        self.velocity = self.velocity * (1.0 / (1.0 + self.linear_damping * dt))
        self.angular_velocity = self.angular_velocity * (1.0 / (1.0 + self.angular_damping * dt))

    def integrate_velocities(self, dt: float) -> None:
        if self.is_static or dt <= 0.0:
            return
        self.position = self.position + self.velocity * dt
        self.orientation = self.orientation.integrate(self.angular_velocity, dt)
        self.update_inertia_world()

    def integrate(self, dt: float) -> None:
        self.integrate_forces(dt)
        self.integrate_velocities(dt)
        self.clear_forces()

    def kinetic_energy(self) -> float:
        if self.is_static:
            return 0.0
        linear_ke = 0.5 * self.mass * self.velocity.length_squared()
        rot = self.orientation.to_matrix3()
        inertia_world = rot * self.inertia_local * rot.transpose()
        rotational_ke = 0.5 * self.angular_velocity.dot(inertia_world * self.angular_velocity)
        return linear_ke + rotational_ke
