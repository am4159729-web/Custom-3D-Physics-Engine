from .math_utils import sqrt, abs_val, EPSILON
from .collision import Contact


class ContactSolver:
    def __init__(
        self,
        velocity_iterations: int = 10,
        position_iterations: int = 4,
        position_percent: float = 0.2,
        slop: float = 0.005,
        restitution_threshold: float = 1.0,
        warm_start_scale: float = 0.85,
        max_linear_correction: float = 0.2,
    ):
        self.velocity_iterations = int(velocity_iterations)
        self.position_iterations = int(position_iterations)
        self.position_percent = float(position_percent)
        self.slop = float(slop)
        self.restitution_threshold = float(restitution_threshold)
        self.warm_start_scale = float(warm_start_scale)
        self.max_linear_correction = float(max_linear_correction)

    def solve(self, contacts: list[Contact]) -> None:
        if not contacts:
            return
        prepared = self._prepare_contacts(contacts)
        self._warm_start(prepared)
        self.solve_velocities(prepared)
        self.solve_positions(contacts)

    def _build_tangent_basis(self, normal):
        vec_cls = type(normal)
        if abs_val(normal.x) >= 0.57735:
            t1 = vec_cls(normal.y, -normal.x, 0.0)
        else:
            t1 = vec_cls(0.0, normal.z, -normal.y)
        t1 = t1 / sqrt(t1.length_squared())
        t2 = normal.cross(t1)
        return t1, t2

    def _effective_mass(self, a, b, inv_mass_sum: float, ra, rb, axis) -> float:
        ra_cross = ra.cross(axis)
        rb_cross = rb.cross(axis)
        ang_a = ra_cross.dot(a.inv_inertia_world * ra_cross)
        ang_b = rb_cross.dot(b.inv_inertia_world * rb_cross)
        denom = inv_mass_sum + ang_a + ang_b
        return 1.0 / denom if denom > EPSILON else 0.0

    def _prepare_contacts(self, contacts: list[Contact]) -> list[dict]:
        prepared = []
        for contact in contacts:
            a = contact.body_a
            b = contact.body_b
            inv_mass_sum = a.inv_mass + b.inv_mass
            if inv_mass_sum <= EPSILON:
                continue

            if not hasattr(contact, "normal_impulse"):
                contact.normal_impulse = 0.0
            if not hasattr(contact, "tangent_impulse_1"):
                contact.tangent_impulse_1 = 0.0
            if not hasattr(contact, "tangent_impulse_2"):
                contact.tangent_impulse_2 = 0.0

            ra = contact.point - a.position
            rb = contact.point - b.position
            normal = contact.normal
            t1, t2 = self._build_tangent_basis(normal)

            normal_mass = self._effective_mass(a, b, inv_mass_sum, ra, rb, normal)
            if normal_mass <= 0.0:
                continue
            tangent_mass_1 = self._effective_mass(a, b, inv_mass_sum, ra, rb, t1)
            tangent_mass_2 = self._effective_mass(a, b, inv_mass_sum, ra, rb, t2)

            rv = b.get_velocity_at_point(contact.point) - a.get_velocity_at_point(contact.point)
            vn = rv.dot(normal)
            e = a.restitution if a.restitution < b.restitution else b.restitution
            restitution_bias = -e * vn if -vn > self.restitution_threshold else 0.0

            mu_s = sqrt(a.static_friction * b.static_friction)
            mu_d = sqrt(a.dynamic_friction * b.dynamic_friction)

            prepared.append({
                "contact": contact,
                "a": a,
                "b": b,
                "ra": ra,
                "rb": rb,
                "normal": normal,
                "t1": t1,
                "t2": t2,
                "normal_mass": normal_mass,
                "tangent_mass_1": tangent_mass_1,
                "tangent_mass_2": tangent_mass_2,
                "restitution_bias": restitution_bias,
                "mu_s": mu_s,
                "mu_d": mu_d,
            })
        return prepared

    def _warm_start(self, prepared: list[dict]) -> None:
        scale = self.warm_start_scale
        if scale <= 0.0:
            return
        for item in prepared:
            contact = item["contact"]
            jn = contact.normal_impulse * scale
            jt1 = contact.tangent_impulse_1 * scale
            jt2 = contact.tangent_impulse_2 * scale
            contact.normal_impulse = jn
            contact.tangent_impulse_1 = jt1
            contact.tangent_impulse_2 = jt2

            if jn != 0.0 or jt1 != 0.0 or jt2 != 0.0:
                impulse = item["normal"] * jn + item["t1"] * jt1 + item["t2"] * jt2
                item["a"].apply_impulse(-impulse, item["ra"])
                item["b"].apply_impulse(impulse, item["rb"])

    def solve_velocities(self, prepared: list[dict]) -> None:
        for _ in range(self.velocity_iterations):
            for item in prepared:
                self._resolve_velocity(item)

    def _resolve_velocity(self, item: dict) -> None:
        contact = item["contact"]
        a = item["a"]
        b = item["b"]
        ra = item["ra"]
        rb = item["rb"]
        normal = item["normal"]
        t1 = item["t1"]
        t2 = item["t2"]

        rv = b.get_velocity_at_point(contact.point) - a.get_velocity_at_point(contact.point)
        vn = rv.dot(normal)
        delta_jn = (item["restitution_bias"] - vn) * item["normal_mass"]

        old_jn = contact.normal_impulse
        new_jn = old_jn + delta_jn
        if new_jn < 0.0:
            new_jn = 0.0
        applied_jn = new_jn - old_jn
        contact.normal_impulse = new_jn

        if applied_jn != 0.0:
            normal_impulse = normal * applied_jn
            a.apply_impulse(-normal_impulse, ra)
            b.apply_impulse(normal_impulse, rb)

        rv = b.get_velocity_at_point(contact.point) - a.get_velocity_at_point(contact.point)
        delta_jt1 = -rv.dot(t1) * item["tangent_mass_1"]
        delta_jt2 = -rv.dot(t2) * item["tangent_mass_2"]

        old_jt1 = contact.tangent_impulse_1
        old_jt2 = contact.tangent_impulse_2
        new_jt1 = old_jt1 + delta_jt1
        new_jt2 = old_jt2 + delta_jt2

        max_static = item["mu_s"] * contact.normal_impulse
        jt_sq = new_jt1 * new_jt1 + new_jt2 * new_jt2
        if jt_sq > max_static * max_static:
            if jt_sq > EPSILON * EPSILON:
                scale = (item["mu_d"] * contact.normal_impulse) / sqrt(jt_sq)
                new_jt1 *= scale
                new_jt2 *= scale
            else:
                new_jt1 = 0.0
                new_jt2 = 0.0

        applied_jt1 = new_jt1 - old_jt1
        applied_jt2 = new_jt2 - old_jt2
        contact.tangent_impulse_1 = new_jt1
        contact.tangent_impulse_2 = new_jt2

        if applied_jt1 != 0.0 or applied_jt2 != 0.0:
            friction_impulse = t1 * applied_jt1 + t2 * applied_jt2
            a.apply_impulse(-friction_impulse, ra)
            b.apply_impulse(friction_impulse, rb)

    def solve_positions(self, contacts: list[Contact]) -> None:
        start_positions = {}
        for contact in contacts:
            a = contact.body_a
            b = contact.body_b
            if id(a) not in start_positions:
                start_positions[id(a)] = a.position
            if id(b) not in start_positions:
                start_positions[id(b)] = b.position

        for _ in range(self.position_iterations):
            for contact in contacts:
                self._resolve_position(contact, start_positions)

    def _resolve_position(self, contact: Contact, start_positions: dict) -> None:
        a = contact.body_a
        b = contact.body_b
        inv_mass_sum = a.inv_mass + b.inv_mass
        if inv_mass_sum <= EPSILON:
            return

        da = a.position - start_positions[id(a)]
        db = b.position - start_positions[id(b)]
        current_pen = contact.penetration - (db - da).dot(contact.normal)

        penetration = current_pen - self.slop
        if penetration <= 0.0:
            return

        scaled_pen = penetration * self.position_percent
        if scaled_pen > self.max_linear_correction:
            scaled_pen = self.max_linear_correction

        correction = contact.normal * (scaled_pen / inv_mass_sum)
        if not a.is_static:
            a.position = a.position - correction * a.inv_mass
        if not b.is_static:
            b.position = b.position + correction * b.inv_mass
