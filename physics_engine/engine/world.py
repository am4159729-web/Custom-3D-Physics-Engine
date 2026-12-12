from .vector3 import Vector3
from .rigidbody import RigidBody
from .collision import Contact, ContactCache, detect_collisions
from .solver import ContactSolver


class PhysicsWorld:
    def __init__(
        self,
        gravity: Vector3 = None,
        solver: ContactSolver = None,
        substeps: int = 1
    ):
        self.gravity = Vector3(0.0, -9.81, 0.0) if gravity is None else gravity.copy()
        self.solver = ContactSolver() if solver is None else solver
        self.substeps = 1 if int(substeps) < 1 else int(substeps)
        self.contact_cache = ContactCache()
        self.bodies: list[RigidBody] = []
        self.contacts: list[Contact] = []
        self.time = 0.0

    def add_body(self, body: RigidBody) -> RigidBody:
        self.bodies.append(body)
        return body

    def remove_body(self, body: RigidBody) -> None:
        if body in self.bodies:
            self.bodies.remove(body)

    def clear(self) -> None:
        self.bodies.clear()
        self.contacts.clear()
        self.contact_cache.clear()
        self.time = 0.0

    def set_gravity(self, gravity: Vector3) -> None:
        self.gravity = gravity.copy()

    def apply_global_force(self, force: Vector3) -> None:
        for body in self.bodies:
            if not body.is_static:
                body.apply_force(force)

    def step(self, dt: float) -> list[Contact]:
        if dt <= 0.0:
            return []

        for body in self.bodies:
            if not body.is_static:
                body.apply_force(self.gravity * body.mass)

        sub_dt = dt / self.substeps
        last_contacts: list[Contact] = []

        for _ in range(self.substeps):
            for body in self.bodies:
                body.integrate_forces(sub_dt)

            last_contacts = detect_collisions(self.bodies)
            self.contact_cache.warm_start(last_contacts)
            self.solver.solve(last_contacts)

            for body in self.bodies:
                body.integrate_velocities(sub_dt)

            self.contact_cache.store(last_contacts)

        for body in self.bodies:
            body.clear_forces()

        self.contacts = last_contacts
        self.time += dt
        return self.contacts

    def total_kinetic_energy(self) -> float:
        total = 0.0
        for body in self.bodies:
            total += body.kinetic_energy()
        return total
