from .math_utils import sqrt, abs_val, EPSILON
from .collision import Contact


class ContactSolver:
    def __init__(
        self,
        velocity_iterations: int = 10,
        position_iterations: int = 4,
        position_percent: float = 0.4,
        slop: float = 0.005,
        restitution_threshold: float = 1.0
    ):
        self.velocity_iterations = int(velocity_iterations)
        self.position_iterations = int(position_iterations)
        self.position_percent = float(position_percent)
        self.slop = float(slop)
        self.restitution_threshold = float(restitution_threshold)

    def solve(self, contacts: list[Contact]) -> None:
        if not contacts:
            return
        self.solve_velocities(contacts)
        self.solve_positions(contacts)

    def solve_velocities(self, contacts: list[Contact]) -> None:
        for iteration in range(self.velocity_iterations):
            apply_restitution = iteration == 0
            for contact in contacts:
                self._resolve_velocity(contact, apply_restitution)

    def solve_positions(self, contacts: list[Contact]) -> None:
        for _ in range(self.position_iterations):
            for contact in contacts:
                self._resolve_position(contact)

    def _resolve_velocity(self, contact: Contact, apply_restitution: bool) -> None:
        a = contact.body_a
        b = contact.body_b
        inv_mass_sum = a.inv_mass + b.inv_mass
        if inv_mass_sum <= EPSILON:
            return

        ra = contact.point - a.position
        rb = contact.point - b.position
        normal = contact.normal

        rv = b.get_velocity_at_point(contact.point) - a.get_velocity_at_point(contact.point)
        vel_along_normal = rv.dot(normal)
        if vel_along_normal > 0.0:
            return

        if apply_restitution and -vel_along_normal > self.restitution_threshold:
            e = a.restitution if a.restitution < b.restitution else b.restitution
        else:
            e = 0.0

        ra_cross_n = ra.cross(normal)
        rb_cross_n = rb.cross(normal)
        ang_term_a = ra_cross_n.dot(a.inv_inertia_world * ra_cross_n)
        ang_term_b = rb_cross_n.dot(b.inv_inertia_world * rb_cross_n)
        denom = inv_mass_sum + ang_term_a + ang_term_b
        if denom <= EPSILON:
            return

        j = -(1.0 + e) * vel_along_normal / denom
        impulse = normal * j
        a.apply_impulse(-impulse, ra)
        b.apply_impulse(impulse, rb)

        rv = b.get_velocity_at_point(contact.point) - a.get_velocity_at_point(contact.point)
        tangent_vec = rv - normal * rv.dot(normal)
        tangent_len_sq = tangent_vec.length_squared()
        if tangent_len_sq <= EPSILON * EPSILON:
            return

        tangent = tangent_vec / sqrt(tangent_len_sq)
        ra_cross_t = ra.cross(tangent)
        rb_cross_t = rb.cross(tangent)
        ang_t_a = ra_cross_t.dot(a.inv_inertia_world * ra_cross_t)
        ang_t_b = rb_cross_t.dot(b.inv_inertia_world * rb_cross_t)
        denom_t = inv_mass_sum + ang_t_a + ang_t_b
        if denom_t <= EPSILON:
            return

        jt = -rv.dot(tangent) / denom_t
        mu_s = sqrt(a.static_friction * b.static_friction)
        mu_d = sqrt(a.dynamic_friction * b.dynamic_friction)

        if abs_val(jt) < j * mu_s:
            friction_impulse = tangent * jt
        else:
            friction_impulse = tangent * (-j * mu_d)

        a.apply_impulse(-friction_impulse, ra)
        b.apply_impulse(friction_impulse, rb)

    def _resolve_position(self, contact: Contact) -> None:
        a = contact.body_a
        b = contact.body_b
        inv_mass_sum = a.inv_mass + b.inv_mass
        if inv_mass_sum <= EPSILON:
            return

        penetration = contact.penetration - self.slop
        if penetration <= 0.0:
            return

        correction_mag = (penetration / inv_mass_sum) * self.position_percent
        correction = contact.normal * correction_mag

        if not a.is_static:
            a.position = a.position - correction * a.inv_mass
        if not b.is_static:
            b.position = b.position + correction * b.inv_mass
