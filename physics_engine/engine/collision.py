from .math_utils import sqrt, abs_val, clamp, EPSILON
from .vector3 import Vector3
from .quaternion import Quaternion
from .shapes import Sphere, Box, Cylinder, CompoundShape, Plane
from .rigidbody import RigidBody


class Contact:
    def __init__(
        self,
        body_a: RigidBody,
        body_b: RigidBody,
        point: Vector3,
        normal: Vector3,
        penetration: float,
    ):
        self.body_a = body_a
        self.body_b = body_b
        self.point = point.copy()
        self.normal = normal.normalized()
        self.penetration = float(penetration)

        self.local_point_a = body_a.world_to_local(self.point)
        self.local_point_b = body_b.world_to_local(self.point)
        self.normal_impulse = 0.0
        self.tangent_impulse_1 = 0.0
        self.tangent_impulse_2 = 0.0

    def __repr__(self) -> str:
        return f"Contact(point={self.point!r}, normal={self.normal!r}, pen={self.penetration:.4f})"


class ContactCache:
    def __init__(self, match_distance: float = 0.05, min_normal_dot: float = 0.9):
        self.match_dist_sq = float(match_distance) * float(match_distance)
        self.min_normal_dot = float(min_normal_dot)
        self._cache: dict[tuple[int, int], list[Contact]] = {}

    def warm_start(self, contacts: list[Contact]) -> None:
        if not self._cache:
            return
        used: dict[tuple[int, int], set[int]] = {}
        for contact in contacts:
            key = (id(contact.body_a), id(contact.body_b))
            old_list = self._cache.get(key)
            if not old_list:
                continue

            used_indices = used.setdefault(key, set())
            best_idx = -1
            best_dist_sq = self.match_dist_sq

            for idx, old in enumerate(old_list):
                if idx in used_indices:
                    continue
                if old.normal.dot(contact.normal) < self.min_normal_dot:
                    continue
                da_sq = (contact.local_point_a - old.local_point_a).length_squared()
                db_sq = (contact.local_point_b - old.local_point_b).length_squared()
                dist_sq = da_sq if da_sq > db_sq else db_sq
                if dist_sq < best_dist_sq:
                    best_dist_sq = dist_sq
                    best_idx = idx

            if best_idx != -1:
                used_indices.add(best_idx)
                matched = old_list[best_idx]
                contact.normal_impulse = matched.normal_impulse
                contact.tangent_impulse_1 = matched.tangent_impulse_1
                contact.tangent_impulse_2 = matched.tangent_impulse_2

    def store(self, contacts: list[Contact]) -> None:
        new_cache: dict[tuple[int, int], list[Contact]] = {}
        for contact in contacts:
            key = (id(contact.body_a), id(contact.body_b))
            new_cache.setdefault(key, []).append(contact)
        self._cache = new_cache

    def clear(self) -> None:
        self._cache.clear()


class _PartProxy:
    def __init__(self, parent: RigidBody, shape, position: Vector3, orientation: Quaternion):
        self.parent = parent
        self.shape = shape
        self.position = position
        self.orientation = orientation

    def world_to_local(self, world_point: Vector3) -> Vector3:
        return self.orientation.conjugate().rotate_vector(world_point - self.position)

    def local_to_world(self, local_point: Vector3) -> Vector3:
        return self.position + self.orientation.rotate_vector(local_point)


def broadphase_pairs(bodies: list[RigidBody]) -> list[tuple[RigidBody, RigidBody]]:
    aabbs = [body.get_aabb() for body in bodies]
    pairs = []
    n = len(bodies)
    for i in range(n):
        body_a = bodies[i]
        aabb_a = aabbs[i]
        for j in range(i + 1, n):
            body_b = bodies[j]
            if body_a.is_static and body_b.is_static:
                continue
            if aabb_a.overlaps(aabbs[j]):
                pairs.append((body_a, body_b))
    return pairs


def detect_collisions(bodies: list[RigidBody]) -> list[Contact]:
    contacts = []
    for body_a, body_b in broadphase_pairs(bodies):
        contacts.extend(collide_bodies(body_a, body_b))
    return contacts


def _extract_part_proxies(
    body: RigidBody,
    shape=None,
    position: Vector3 = None,
    orientation: Quaternion = None,
) -> list[_PartProxy]:
    s = body.shape if shape is None else shape
    pos = body.position if position is None else position
    ori = body.orientation if orientation is None else orientation
    if isinstance(s, CompoundShape):
        proxies = []
        for part in s.parts:
            world_pos = pos + ori.rotate_vector(part.position)
            world_ori = (ori * part.orientation).normalized()
            proxies.extend(_extract_part_proxies(body, part.shape, world_pos, world_ori))
        return proxies
    return [_PartProxy(body, s, pos, ori)]


def _collide_compound(body_a: RigidBody, body_b: RigidBody) -> list[Contact]:
    parts_a = _extract_part_proxies(body_a)
    parts_b = _extract_part_proxies(body_b)
    aabbs_a = [p.shape.compute_aabb(p.position, p.orientation) for p in parts_a]
    aabbs_b = [p.shape.compute_aabb(p.position, p.orientation) for p in parts_b]

    contacts: list[Contact] = []
    for i, pa in enumerate(parts_a):
        aabb_a = aabbs_a[i]
        for j, pb in enumerate(parts_b):
            if not aabb_a.overlaps(aabbs_b[j]):
                continue
            part_contacts = _collide_primitives(pa, pb)
            for c in part_contacts:
                contacts.append(
                    Contact(c.body_a.parent, c.body_b.parent, c.point, c.normal, c.penetration)
                )
    return _deduplicate_contacts(contacts)


def collide_bodies(body_a: RigidBody, body_b: RigidBody) -> list[Contact]:
    if isinstance(body_a.shape, CompoundShape) or isinstance(body_b.shape, CompoundShape):
        return _collide_compound(body_a, body_b)
    return _collide_primitives(body_a, body_b)


def _collide_primitives(body_a, body_b) -> list[Contact]:
    shape_a = body_a.shape
    shape_b = body_b.shape

    if isinstance(shape_a, Sphere) and isinstance(shape_b, Sphere):
        return _collide_sphere_sphere(body_a, body_b)
    if isinstance(shape_a, Sphere) and isinstance(shape_b, Plane):
        return _collide_sphere_plane(body_a, body_b)
    if isinstance(shape_a, Plane) and isinstance(shape_b, Sphere):
        return _collide_sphere_plane(body_b, body_a)
    if isinstance(shape_a, Sphere) and isinstance(shape_b, Box):
        return _collide_sphere_box(body_a, body_b)
    if isinstance(shape_a, Box) and isinstance(shape_b, Sphere):
        return _collide_sphere_box(body_b, body_a)
    if isinstance(shape_a, Sphere) and isinstance(shape_b, Cylinder):
        return _collide_sphere_cylinder(body_a, body_b)
    if isinstance(shape_a, Cylinder) and isinstance(shape_b, Sphere):
        return _collide_sphere_cylinder(body_b, body_a)
    if isinstance(shape_a, Box) and isinstance(shape_b, Plane):
        return _collide_box_plane(body_a, body_b)
    if isinstance(shape_a, Plane) and isinstance(shape_b, Box):
        return _collide_box_plane(body_b, body_a)
    if isinstance(shape_a, Box) and isinstance(shape_b, Box):
        return _collide_box_box(body_a, body_b)
    if isinstance(shape_a, Cylinder) and isinstance(shape_b, Plane):
        return _collide_cylinder_plane(body_a, body_b)
    if isinstance(shape_a, Plane) and isinstance(shape_b, Cylinder):
        return _collide_cylinder_plane(body_b, body_a)
    if isinstance(shape_a, Cylinder) and isinstance(shape_b, Box):
        return _collide_cylinder_box(body_a, body_b)
    if isinstance(shape_a, Box) and isinstance(shape_b, Cylinder):
        return _collide_cylinder_box(body_b, body_a)
    if isinstance(shape_a, Cylinder) and isinstance(shape_b, Cylinder):
        return _collide_cylinder_cylinder(body_a, body_b)
    return []


def _deduplicate_contacts(contacts: list[Contact], min_dist_sq: float = 1e-6) -> list[Contact]:
    unique: list[Contact] = []
    for c in contacts:
        duplicate = False
        for idx, existing in enumerate(unique):
            if (c.point - existing.point).length_squared() < min_dist_sq:
                if c.penetration > existing.penetration:
                    unique[idx] = c
                duplicate = True
                break
        if not duplicate:
            unique.append(c)
    return unique


def _reduce_manifold(contacts: list[Contact]) -> list[Contact]:
    if len(contacts) <= 4:
        return contacts

    n = contacts[0].normal

    i0 = max(range(len(contacts)), key=lambda i: contacts[i].penetration)
    p0 = contacts[i0].point

    i1 = max(
        (i for i in range(len(contacts)) if i != i0),
        key=lambda i: (contacts[i].point - p0).length_squared(),
    )
    p1 = contacts[i1].point

    edge01 = p1 - p0
    i2 = max(
        (i for i in range(len(contacts)) if i not in (i0, i1)),
        key=lambda i: edge01.cross(contacts[i].point - p0).length_squared(),
    )
    p2 = contacts[i2].point

    a, b, c = p0, p1, p2
    if (b - a).cross(c - a).dot(n) < 0.0:
        b, c = c, b

    ab = b - a
    bc = c - b
    ca = a - c

    best_i3 = -1
    best_area = -float("inf")
    for i in range(len(contacts)):
        if i in (i0, i1, i2):
            continue
        pt = contacts[i].point
        area = max(
            -ab.cross(pt - a).dot(n),
            -bc.cross(pt - b).dot(n),
            -ca.cross(pt - c).dot(n),
        )
        if area > best_area:
            best_area = area
            best_i3 = i

    if best_i3 == -1:
        return [contacts[i0], contacts[i1], contacts[i2]]
    return [contacts[i0], contacts[i1], contacts[i2], contacts[best_i3]]


def _collide_sphere_sphere(body_a, body_b) -> list[Contact]:
    ra = body_a.shape.radius
    rb = body_b.shape.radius
    radius_sum = ra + rb

    delta = body_b.position - body_a.position
    dist_sq = delta.length_squared()
    if dist_sq >= radius_sum * radius_sum:
        return []

    dist = sqrt(dist_sq)
    if dist < EPSILON:
        normal = Vector3.up()
        penetration = radius_sum
        point = body_a.position.copy()
    else:
        normal = delta / dist
        penetration = radius_sum - dist
        point = body_a.position + normal * (ra - penetration * 0.5)

    return [Contact(body_a, body_b, point, normal, penetration)]


def _collide_sphere_plane(body_a, body_b) -> list[Contact]:
    sphere = body_a.shape
    plane = body_b.shape

    dist = plane.normal.dot(body_a.position) - plane.distance
    if dist > sphere.radius + 1e-4:
        return []

    penetration = sphere.radius - dist
    if penetration < 0.0:
        penetration = 0.0
    normal = -plane.normal
    point = body_a.position - plane.normal * dist
    return [Contact(body_a, body_b, point, normal, penetration)]


def _collide_sphere_box(body_a, body_b) -> list[Contact]:
    sphere = body_a.shape
    box = body_b.shape
    he = box.half_extents

    local_center = body_b.world_to_local(body_a.position)
    closest_local = Vector3(
        clamp(local_center.x, -he.x, he.x),
        clamp(local_center.y, -he.y, he.y),
        clamp(local_center.z, -he.z, he.z),
    )

    diff = local_center - closest_local
    dist_sq = diff.length_squared()
    if dist_sq >= sphere.radius * sphere.radius:
        return []

    if dist_sq < EPSILON * EPSILON:
        dx = he.x - abs_val(local_center.x)
        dy = he.y - abs_val(local_center.y)
        dz = he.z - abs_val(local_center.z)

        if dx <= dy and dx <= dz:
            sx = 1.0 if local_center.x >= 0.0 else -1.0
            normal_local = Vector3(-sx, 0.0, 0.0)
            closest_local = Vector3(sx * he.x, local_center.y, local_center.z)
            penetration = sphere.radius + dx
        elif dy <= dz:
            sy = 1.0 if local_center.y >= 0.0 else -1.0
            normal_local = Vector3(0.0, -sy, 0.0)
            closest_local = Vector3(local_center.x, sy * he.y, local_center.z)
            penetration = sphere.radius + dy
        else:
            sz = 1.0 if local_center.z >= 0.0 else -1.0
            normal_local = Vector3(0.0, 0.0, -sz)
            closest_local = Vector3(local_center.x, local_center.y, sz * he.z)
            penetration = sphere.radius + dz
    else:
        dist = sqrt(dist_sq)
        normal_local = -(diff / dist)
        penetration = sphere.radius - dist

    normal_world = body_b.orientation.rotate_vector(normal_local).normalized()
    point_world = body_b.local_to_world(closest_local)
    return [Contact(body_a, body_b, point_world, normal_world, penetration)]


def _collide_sphere_cylinder(body_a, body_b) -> list[Contact]:
    sphere = body_a.shape
    cyl = body_b.shape
    r = cyl.radius
    hh = cyl.half_height

    local_center = body_b.world_to_local(body_a.position)
    cy = clamp(local_center.y, -hh, hh)
    radial_sq = local_center.x * local_center.x + local_center.z * local_center.z
    if radial_sq > r * r:
        radial_len = sqrt(radial_sq)
        scale = r / radial_len
        cx = local_center.x * scale
        cz = local_center.z * scale
    else:
        cx = local_center.x
        cz = local_center.z

    closest_local = Vector3(cx, cy, cz)
    diff = local_center - closest_local
    dist_sq = diff.length_squared()
    if dist_sq >= sphere.radius * sphere.radius:
        return []

    if dist_sq < EPSILON * EPSILON:
        dy = hh - abs_val(local_center.y)
        radial_len = sqrt(radial_sq) if radial_sq > 0.0 else 0.0
        dr = r - radial_len
        if dy <= dr:
            sy = 1.0 if local_center.y >= 0.0 else -1.0
            normal_local = Vector3(0.0, -sy, 0.0)
            closest_local = Vector3(local_center.x, sy * hh, local_center.z)
            penetration = sphere.radius + dy
        else:
            if radial_len > EPSILON:
                nx = local_center.x / radial_len
                nz = local_center.z / radial_len
            else:
                nx = 1.0
                nz = 0.0
            normal_local = Vector3(-nx, 0.0, -nz)
            closest_local = Vector3(nx * r, local_center.y, nz * r)
            penetration = sphere.radius + dr
    else:
        dist = sqrt(dist_sq)
        normal_local = -(diff / dist)
        penetration = sphere.radius - dist

    normal_world = body_b.orientation.rotate_vector(normal_local).normalized()
    point_world = body_b.local_to_world(closest_local)
    return [Contact(body_a, body_b, point_world, normal_world, penetration)]


def _collide_box_plane(body_a, body_b) -> list[Contact]:
    box = body_a.shape
    plane = body_b.shape
    vertices = box.get_world_vertices(body_a.position, body_a.orientation)

    contacts = []
    normal = -plane.normal
    for v in vertices:
        dist = plane.normal.dot(v) - plane.distance
        if dist <= 1e-4:
            penetration = -dist if dist < 0.0 else 0.0
            contacts.append(Contact(body_a, body_b, v, normal, penetration))
    return _reduce_manifold(contacts)


def _cylinder_local_basis(orientation: Quaternion) -> tuple[Vector3, Vector3]:
    u = orientation.rotate_vector(Vector3(1.0, 0.0, 0.0)).normalized()
    v = orientation.rotate_vector(Vector3(0.0, 0.0, 1.0)).normalized()
    return u, v


def _cylinder_cap_polygon(center: Vector3, u: Vector3, v: Vector3, radius: float) -> list[Vector3]:
    d = 0.7071067811865476 * radius
    ur = u * radius
    vr = v * radius
    ud = u * d
    vd = v * d
    return [
        center + ur,
        center + ud + vd,
        center + vr,
        center - ud + vd,
        center - ur,
        center - ud - vd,
        center - vr,
        center + ud - vd,
    ]


def _cylinder_prism_normals(u: Vector3, v: Vector3) -> list[Vector3]:
    d = 0.7071067811865476
    return [
        u,
        (u + v) * d,
        v,
        (-u + v) * d,
        -u,
        (-u - v) * d,
        -v,
        (u - v) * d,
    ]


def _project_box_radius(axes: list[Vector3], extents: list[float], axis: Vector3) -> float:
    return (
        extents[0] * abs_val(axes[0].dot(axis))
        + extents[1] * abs_val(axes[1].dot(axis))
        + extents[2] * abs_val(axes[2].dot(axis))
    )


def _project_cylinder_radius(cyl_axis: Vector3, radius: float, half_height: float, axis: Vector3) -> float:
    d = abs_val(cyl_axis.dot(axis))
    sin_sq = 1.0 - d * d
    radial = radius * (sqrt(sin_sq) if sin_sq > 0.0 else 0.0)
    return half_height * d + radial


def _cylinder_support(
    pos: Vector3,
    axis: Vector3,
    radius: float,
    half_height: float,
    direction: Vector3,
) -> Vector3:
    d_dot_a = axis.dot(direction)
    h_sign = 1.0 if d_dot_a >= 0.0 else -1.0
    radial = direction - axis * d_dot_a
    rad_len_sq = radial.length_squared()
    if rad_len_sq > 1e-12:
        radial_offset = radial * (radius / sqrt(rad_len_sq))
    else:
        radial_offset = Vector3(0.0, 0.0, 0.0)
    return pos + axis * (h_sign * half_height) + radial_offset


def _clip_polygon_against_plane(
    vertices: list[Vector3],
    plane_normal: Vector3,
    plane_offset: float,
) -> list[Vector3]:
    if not vertices:
        return []
    output = []
    prev_v = vertices[-1]
    prev_d = plane_normal.dot(prev_v) - plane_offset
    for curr_v in vertices:
        curr_d = plane_normal.dot(curr_v) - plane_offset
        prev_in = prev_d <= 1e-6
        curr_in = curr_d <= 1e-6
        if curr_in:
            if not prev_in:
                denom = prev_d - curr_d
                t = clamp(prev_d / denom, 0.0, 1.0) if abs_val(denom) > 1e-12 else 0.0
                output.append(prev_v + (curr_v - prev_v) * t)
            output.append(curr_v)
        elif prev_in:
            denom = prev_d - curr_d
            t = clamp(prev_d / denom, 0.0, 1.0) if abs_val(denom) > 1e-12 else 0.0
            output.append(prev_v + (curr_v - prev_v) * t)
        prev_v = curr_v
        prev_d = curr_d
    return output


def _clip_segment_against_plane(
    p1: Vector3,
    p2: Vector3,
    plane_normal: Vector3,
    plane_offset: float,
):
    d1 = plane_normal.dot(p1) - plane_offset
    d2 = plane_normal.dot(p2) - plane_offset
    if d1 > 1e-6 and d2 > 1e-6:
        return None
    if d1 <= 1e-6 and d2 <= 1e-6:
        return p1, p2
    denom = d1 - d2
    t = clamp(d1 / denom, 0.0, 1.0) if abs_val(denom) > 1e-12 else 0.0
    mid = p1 + (p2 - p1) * t
    if d1 > 1e-6:
        return mid, p2
    return p1, mid


def _closest_point_on_segment(p: Vector3, a: Vector3, b: Vector3) -> Vector3:
    ab = b - a
    ab_len_sq = ab.length_squared()
    if ab_len_sq <= EPSILON:
        return a
    t = clamp((p - a).dot(ab) / ab_len_sq, 0.0, 1.0)
    return a + ab * t


def _closest_points_segments(
    p1: Vector3,
    q1: Vector3,
    p2: Vector3,
    q2: Vector3,
) -> tuple[Vector3, Vector3]:
    d1 = q1 - p1
    d2 = q2 - p2
    r = p1 - p2
    a = d1.dot(d1)
    e = d2.dot(d2)
    f = d2.dot(r)

    if a <= EPSILON and e <= EPSILON:
        return p1, p2
    if a <= EPSILON:
        s = 0.0
        t = clamp(f / e, 0.0, 1.0)
    else:
        c = d1.dot(r)
        if e <= EPSILON:
            t = 0.0
            s = clamp(-c / a, 0.0, 1.0)
        else:
            b = d1.dot(d2)
            denom = a * e - b * b
            if denom > EPSILON:
                s = clamp((b * f - c * e) / denom, 0.0, 1.0)
            else:
                s = 0.0
            t = (b * s + f) / e
            if t < 0.0:
                t = 0.0
                s = clamp(-c / a, 0.0, 1.0)
            elif t > 1.0:
                t = 1.0
                s = clamp((b - c) / a, 0.0, 1.0)

    return p1 + d1 * s, p2 + d2 * t


def _collide_cylinder_plane(body_a, body_b) -> list[Contact]:
    cyl = body_a.shape
    plane = body_b.shape
    n = plane.normal
    axis = cyl.get_world_axis(body_a.orientation)
    r = cyl.radius
    hh = cyl.half_height

    proj = abs_val(axis.dot(n))
    sin_sq = 1.0 - proj * proj
    extent = hh * proj + r * (sqrt(sin_sq) if sin_sq > 0.0 else 0.0)
    center_dist = n.dot(body_a.position) - plane.distance
    if center_dist - extent > 1e-4:
        return []

    cap_dir = -axis if axis.dot(n) >= 0.0 else axis
    lower_center = body_a.position + cap_dir * hh
    upper_center = body_a.position - cap_dir * hh

    candidates: list[Vector3] = []
    radial = -n + axis * axis.dot(n)
    rad_len_sq = radial.length_squared()
    if rad_len_sq > 1e-10:
        rad_dir = radial / sqrt(rad_len_sq)
        candidates.append(lower_center + rad_dir * r)
        candidates.append(upper_center + rad_dir * r)

    if proj > 0.9:
        u, v = _cylinder_local_basis(body_a.orientation)
        candidates.append(lower_center + u * r)
        candidates.append(lower_center - u * r)
        candidates.append(lower_center + v * r)
        candidates.append(lower_center - v * r)

    normal = -n
    contacts: list[Contact] = []
    for p in candidates:
        dist = n.dot(p) - plane.distance
        if dist <= 1e-4:
            pen = -dist if dist < 0.0 else 0.0
            contacts.append(Contact(body_a, body_b, p, normal, pen))

    contacts = _deduplicate_contacts(contacts)
    return _reduce_manifold(contacts)


def _collide_box_box(body_a, body_b) -> list[Contact]:
    box_a = body_a.shape
    box_b = body_b.shape

    axes_a = box_a.get_world_axes(body_a.orientation)
    axes_b = box_b.get_world_axes(body_b.orientation)
    he_a = [box_a.half_extents.x, box_a.half_extents.y, box_a.half_extents.z]
    he_b = [box_b.half_extents.x, box_b.half_extents.y, box_b.half_extents.z]

    delta = body_b.position - body_a.position

    min_overlap = float("inf")
    best_axis = Vector3.up()
    best_index = -1

    for i in range(3):
        axis = axes_a[i]
        ra = he_a[i]
        rb = _project_box_radius(axes_b, he_b, axis)
        overlap = ra + rb - abs_val(delta.dot(axis))
        if overlap < -1e-4:
            return []
        if overlap < min_overlap:
            min_overlap = overlap
            best_axis = axis
            best_index = i

    for i in range(3):
        axis = axes_b[i]
        ra = _project_box_radius(axes_a, he_a, axis)
        rb = he_b[i]
        overlap = ra + rb - abs_val(delta.dot(axis))
        if overlap < -1e-4:
            return []
        if overlap < min_overlap * 0.98 - 1e-4:
            min_overlap = overlap
            best_axis = axis
            best_index = 3 + i

    for i in range(3):
        for j in range(3):
            raw_axis = axes_a[i].cross(axes_b[j])
            len_sq = raw_axis.length_squared()
            if len_sq < 1e-6:
                continue
            axis = raw_axis / sqrt(len_sq)
            ra = _project_box_radius(axes_a, he_a, axis)
            rb = _project_box_radius(axes_b, he_b, axis)
            overlap = ra + rb - abs_val(delta.dot(axis))
            if overlap < -1e-4:
                return []
            if overlap < min_overlap * 0.95 - 1e-3:
                min_overlap = overlap
                best_axis = axis
                best_index = 6 + i * 3 + j

    if best_axis.dot(delta) < 0.0:
        best_axis = -best_axis

    if best_index < 6:
        if best_index < 3:
            ref_pos = body_a.position
            ref_axes = axes_a
            ref_he = he_a
            ref_idx = best_index
            ref_normal = best_axis
            inc_pos = body_b.position
            inc_axes = axes_b
            inc_he = he_b
        else:
            ref_pos = body_b.position
            ref_axes = axes_b
            ref_he = he_b
            ref_idx = best_index - 3
            ref_normal = -best_axis
            inc_pos = body_a.position
            inc_axes = axes_a
            inc_he = he_a

        inc_idx = 0
        max_dot = -1.0
        for i in range(3):
            d = abs_val(inc_axes[i].dot(ref_normal))
            if d > max_dot:
                max_dot = d
                inc_idx = i

        inc_face_normal = -inc_axes[inc_idx] if inc_axes[inc_idx].dot(ref_normal) > 0.0 else inc_axes[inc_idx]
        inc_center = inc_pos + inc_face_normal * inc_he[inc_idx]

        other_inc = [k for k in range(3) if k != inc_idx]
        u = inc_axes[other_inc[0]] * inc_he[other_inc[0]]
        v = inc_axes[other_inc[1]] * inc_he[other_inc[1]]

        polygon = [
            inc_center + u + v,
            inc_center - u + v,
            inc_center - u - v,
            inc_center + u - v,
        ]

        other_ref = [k for k in range(3) if k != ref_idx]
        for s_idx in other_ref:
            side_axis = ref_axes[s_idx]
            side_ext = ref_he[s_idx]
            polygon = _clip_polygon_against_plane(polygon, side_axis, side_axis.dot(ref_pos) + side_ext)
            polygon = _clip_polygon_against_plane(polygon, -side_axis, (-side_axis).dot(ref_pos) + side_ext)

        ref_plane_offset = ref_normal.dot(ref_pos) + ref_he[ref_idx]
        contacts = []
        for p in polygon:
            dist = ref_normal.dot(p) - ref_plane_offset
            if dist <= 1e-4:
                pen = -dist if dist < 0.0 else 0.0
                contacts.append(Contact(body_a, body_b, p, best_axis, pen))
        contacts = _deduplicate_contacts(contacts)
        return _reduce_manifold(contacts)

    edge_idx = best_index - 6
    i = edge_idx // 3
    j = edge_idx % 3

    pa = body_a.position.copy()
    for k in range(3):
        if k != i:
            sign = 1.0 if axes_a[k].dot(best_axis) >= 0.0 else -1.0
            pa = pa + axes_a[k] * (sign * he_a[k])

    pb = body_b.position.copy()
    for k in range(3):
        if k != j:
            sign = 1.0 if axes_b[k].dot(-best_axis) >= 0.0 else -1.0
            pb = pb + axes_b[k] * (sign * he_b[k])

    da = axes_a[i] * he_a[i]
    db = axes_b[j] * he_b[j]
    c1, c2 = _closest_points_segments(pa - da, pa + da, pb - db, pb + db)
    point = (c1 + c2) * 0.5
    pen = min_overlap if min_overlap > 0.0 else 0.0
    return [Contact(body_a, body_b, point, best_axis, pen)]


def _collide_cylinder_box(body_a, body_b) -> list[Contact]:
    cyl = body_a.shape
    box = body_b.shape
    cyl_pos = body_a.position
    cyl_axis = cyl.get_world_axis(body_a.orientation)
    r = cyl.radius
    hh = cyl.half_height

    box_pos = body_b.position
    axes_b = box.get_world_axes(body_b.orientation)
    he_b = [box.half_extents.x, box.half_extents.y, box.half_extents.z]
    delta = box_pos - cyl_pos

    min_overlap = float("inf")
    best_axis = Vector3.up()
    best_kind = 0
    best_box_idx = -1

    ra = hh
    rb = _project_box_radius(axes_b, he_b, cyl_axis)
    overlap = ra + rb - abs_val(delta.dot(cyl_axis))
    if overlap < -1e-4:
        return []
    min_overlap = overlap
    best_axis = cyl_axis
    best_kind = 0

    for i in range(3):
        axis = axes_b[i]
        ra = _project_cylinder_radius(cyl_axis, r, hh, axis)
        rb = he_b[i]
        overlap = ra + rb - abs_val(delta.dot(axis))
        if overlap < -1e-4:
            return []
        if overlap < min_overlap * 0.99 - 1e-5:
            min_overlap = overlap
            best_axis = axis
            best_kind = 1
            best_box_idx = i

    extra_axes: list[Vector3] = []
    for i in range(3):
        extra_axes.append(cyl_axis.cross(axes_b[i]))

    sample_pts = [cyl_pos, cyl_pos + cyl_axis * hh, cyl_pos - cyl_axis * hh]
    he_vec = box.half_extents
    for sp in sample_pts:
        lp = body_b.world_to_local(sp)
        cl = Vector3(
            clamp(lp.x, -he_vec.x, he_vec.x),
            clamp(lp.y, -he_vec.y, he_vec.y),
            clamp(lp.z, -he_vec.z, he_vec.z),
        )
        wp = body_b.local_to_world(cl)
        diff = wp - sp
        extra_axes.append(diff)
        extra_axes.append(diff - cyl_axis * diff.dot(cyl_axis))

    box_verts = box.get_world_vertices(box_pos, body_b.orientation)
    for v in box_verts:
        dv = v - cyl_pos
        extra_axes.append(dv - cyl_axis * dv.dot(cyl_axis))

    for raw in extra_axes:
        len_sq = raw.length_squared()
        if len_sq < 1e-8:
            continue
        axis = raw / sqrt(len_sq)
        ra = _project_cylinder_radius(cyl_axis, r, hh, axis)
        rb = _project_box_radius(axes_b, he_b, axis)
        overlap = ra + rb - abs_val(delta.dot(axis))
        if overlap < -1e-4:
            return []
        if overlap < min_overlap * 0.96 - 1e-3:
            min_overlap = overlap
            best_axis = axis
            best_kind = 2
            best_box_idx = -1

    if best_axis.dot(delta) < 0.0:
        best_axis = -best_axis

    pen = min_overlap if min_overlap > 0.0 else 0.0
    cyl_align = abs_val(cyl_axis.dot(best_axis))

    if best_kind == 1 and best_box_idx >= 0:
        ref_normal = -best_axis
        ref_offset = ref_normal.dot(box_pos) + he_b[best_box_idx]
        other_ref = [k for k in range(3) if k != best_box_idx]

        if cyl_align > 0.98:
            cap_sign = 1.0 if cyl_axis.dot(best_axis) >= 0.0 else -1.0
            cap_center = cyl_pos + cyl_axis * (cap_sign * hh)
            u, v = _cylinder_local_basis(body_a.orientation)
            polygon = _cylinder_cap_polygon(cap_center, u, v, r)
            for s_idx in other_ref:
                side_axis = axes_b[s_idx]
                side_ext = he_b[s_idx]
                polygon = _clip_polygon_against_plane(polygon, side_axis, side_axis.dot(box_pos) + side_ext)
                polygon = _clip_polygon_against_plane(polygon, -side_axis, (-side_axis).dot(box_pos) + side_ext)

            contacts = []
            for p in polygon:
                dist = ref_normal.dot(p) - ref_offset
                if dist <= 1e-4:
                    c_pen = -dist if dist < 0.0 else 0.0
                    contacts.append(Contact(body_a, body_b, p, best_axis, c_pen))
            contacts = _deduplicate_contacts(contacts)
            if contacts:
                return _reduce_manifold(contacts)

        elif cyl_align < 0.05:
            radial = best_axis - cyl_axis * cyl_axis.dot(best_axis)
            rad_len = sqrt(radial.length_squared())
            rad_offset = (radial / rad_len) * r if rad_len > EPSILON else Vector3(0.0, 0.0, 0.0)
            seg = (cyl_pos - cyl_axis * hh + rad_offset, cyl_pos + cyl_axis * hh + rad_offset)
            for s_idx in other_ref:
                side_axis = axes_b[s_idx]
                side_ext = he_b[s_idx]
                seg = _clip_segment_against_plane(seg[0], seg[1], side_axis, side_axis.dot(box_pos) + side_ext)
                if seg is None:
                    break
                seg = _clip_segment_against_plane(seg[0], seg[1], -side_axis, (-side_axis).dot(box_pos) + side_ext)
                if seg is None:
                    break
            if seg is not None:
                contacts = []
                for p in seg:
                    dist = ref_normal.dot(p) - ref_offset
                    if dist <= 1e-4:
                        c_pen = -dist if dist < 0.0 else 0.0
                        contacts.append(Contact(body_a, body_b, p, best_axis, c_pen))
                contacts = _deduplicate_contacts(contacts)
                if contacts:
                    return contacts

        p_cyl = _cylinder_support(cyl_pos, cyl_axis, r, hh, best_axis)
        return [Contact(body_a, body_b, p_cyl, best_axis, pen)]

    if best_kind == 0 or cyl_align > 0.98:
        ref_normal = best_axis
        ref_offset = ref_normal.dot(cyl_pos) + hh

        inc_idx = 0
        max_dot = -1.0
        for i in range(3):
            d = abs_val(axes_b[i].dot(ref_normal))
            if d > max_dot:
                max_dot = d
                inc_idx = i

        inc_face_normal = -axes_b[inc_idx] if axes_b[inc_idx].dot(ref_normal) > 0.0 else axes_b[inc_idx]
        inc_center = box_pos + inc_face_normal * he_b[inc_idx]
        other_inc = [k for k in range(3) if k != inc_idx]
        bu = axes_b[other_inc[0]] * he_b[other_inc[0]]
        bv = axes_b[other_inc[1]] * he_b[other_inc[1]]

        polygon = [
            inc_center + bu + bv,
            inc_center - bu + bv,
            inc_center - bu - bv,
            inc_center + bu - bv,
        ]

        cu, cv = _cylinder_local_basis(body_a.orientation)
        for pn in _cylinder_prism_normals(cu, cv):
            polygon = _clip_polygon_against_plane(polygon, pn, pn.dot(cyl_pos) + r)

        contacts = []
        for p in polygon:
            dist = ref_normal.dot(p) - ref_offset
            if dist <= 1e-4:
                c_pen = -dist if dist < 0.0 else 0.0
                contacts.append(Contact(body_a, body_b, p, best_axis, c_pen))
        contacts = _deduplicate_contacts(contacts)
        if contacts:
            return _reduce_manifold(contacts)

    if cyl_align < 0.05:
        radial = best_axis - cyl_axis * cyl_axis.dot(best_axis)
        rad_len = sqrt(radial.length_squared())
        rad_offset = (radial / rad_len) * r if rad_len > EPSILON else Vector3(0.0, 0.0, 0.0)
        c_p1 = cyl_pos - cyl_axis * hh + rad_offset
        c_p2 = cyl_pos + cyl_axis * hh + rad_offset

        max_proj = -float("inf")
        projs = []
        for v in box_verts:
            pv = v.dot(-best_axis)
            projs.append(pv)
            if pv > max_proj:
                max_proj = pv
        support_verts = [v for v, pv in zip(box_verts, projs) if pv >= max_proj - 0.02]

        if len(support_verts) == 1:
            v = support_verts[0]
            q = _closest_point_on_segment(v, c_p1, c_p2)
            return [Contact(body_a, body_b, (v + q) * 0.5, best_axis, pen)]
        if len(support_verts) == 2:
            q1, q2 = _closest_points_segments(c_p1, c_p2, support_verts[0], support_verts[1])
            return [Contact(body_a, body_b, (q1 + q2) * 0.5, best_axis, pen)]

        avg = Vector3(0.0, 0.0, 0.0)
        for v in support_verts:
            avg = avg + v
        avg = avg / float(len(support_verts))
        q = _closest_point_on_segment(avg, c_p1, c_p2)
        return [Contact(body_a, body_b, (avg + q) * 0.5, best_axis, pen)]

    p_cyl = _cylinder_support(cyl_pos, cyl_axis, r, hh, best_axis)
    lp = body_b.world_to_local(p_cyl)
    cl = Vector3(
        clamp(lp.x, -he_vec.x, he_vec.x),
        clamp(lp.y, -he_vec.y, he_vec.y),
        clamp(lp.z, -he_vec.z, he_vec.z),
    )
    p_box = body_b.local_to_world(cl)
    return [Contact(body_a, body_b, (p_cyl + p_box) * 0.5, best_axis, pen)]


def _collide_cylinder_cylinder(body_a, body_b) -> list[Contact]:
    cyl_a = body_a.shape
    cyl_b = body_b.shape
    pos_a = body_a.position
    pos_b = body_b.position
    axis_a = cyl_a.get_world_axis(body_a.orientation)
    axis_b = cyl_b.get_world_axis(body_b.orientation)
    ra_val = cyl_a.radius
    hha = cyl_a.half_height
    rb_val = cyl_b.radius
    hhb = cyl_b.half_height
    delta = pos_b - pos_a

    min_overlap = float("inf")
    best_axis = Vector3.up()
    best_kind = 0

    ov = hha + _project_cylinder_radius(axis_b, rb_val, hhb, axis_a) - abs_val(delta.dot(axis_a))
    if ov < -1e-4:
        return []
    min_overlap = ov
    best_axis = axis_a
    best_kind = 0

    ov = _project_cylinder_radius(axis_a, ra_val, hha, axis_b) + hhb - abs_val(delta.dot(axis_b))
    if ov < -1e-4:
        return []
    if ov < min_overlap * 0.98 - 1e-4:
        min_overlap = ov
        best_axis = axis_b
        best_kind = 1

    a0 = pos_a - axis_a * hha
    a1 = pos_a + axis_a * hha
    b0 = pos_b - axis_b * hhb
    b1 = pos_b + axis_b * hhb
    s1, s2 = _closest_points_segments(a0, a1, b0, b1)
    seg_diff = s2 - s1

    extra_axes = [
        axis_a.cross(axis_b),
        seg_diff,
        seg_diff - axis_a * seg_diff.dot(axis_a),
        seg_diff - axis_b * seg_diff.dot(axis_b),
        delta - axis_a * delta.dot(axis_a),
        delta - axis_b * delta.dot(axis_b),
    ]

    for cap_pt in (b0, b1):
        qa = _closest_point_on_segment(cap_pt, a0, a1)
        d = cap_pt - qa
        extra_axes.append(d)
        extra_axes.append(d - axis_a * d.dot(axis_a))

    for cap_pt in (a0, a1):
        qb = _closest_point_on_segment(cap_pt, b0, b1)
        d = qb - cap_pt
        extra_axes.append(d)
        extra_axes.append(d - axis_b * d.dot(axis_b))

    for raw in extra_axes:
        len_sq = raw.length_squared()
        if len_sq < 1e-8:
            continue
        axis = raw / sqrt(len_sq)
        ra = _project_cylinder_radius(axis_a, ra_val, hha, axis)
        rb = _project_cylinder_radius(axis_b, rb_val, hhb, axis)
        ov = ra + rb - abs_val(delta.dot(axis))
        if ov < -1e-4:
            return []
        if ov < min_overlap * 0.96 - 1e-3:
            min_overlap = ov
            best_axis = axis
            best_kind = 2

    if best_axis.dot(delta) < 0.0:
        best_axis = -best_axis

    pen = min_overlap if min_overlap > 0.0 else 0.0
    align_a = abs_val(axis_a.dot(best_axis))
    align_b = abs_val(axis_b.dot(best_axis))

    if align_a > 0.98 and align_b > 0.98:
        if best_kind != 1:
            ref_pos = pos_a
            ref_normal = best_axis
            ref_hh = hha
            ref_r = ra_val
            ref_u, ref_v = _cylinder_local_basis(body_a.orientation)
            inc_sign = 1.0 if axis_b.dot(-best_axis) >= 0.0 else -1.0
            inc_center = pos_b + axis_b * (inc_sign * hhb)
            inc_u, inc_v = _cylinder_local_basis(body_b.orientation)
            inc_r = rb_val
        else:
            ref_pos = pos_b
            ref_normal = -best_axis
            ref_hh = hhb
            ref_r = rb_val
            ref_u, ref_v = _cylinder_local_basis(body_b.orientation)
            inc_sign = 1.0 if axis_a.dot(best_axis) >= 0.0 else -1.0
            inc_center = pos_a + axis_a * (inc_sign * hha)
            inc_u, inc_v = _cylinder_local_basis(body_a.orientation)
            inc_r = ra_val

        polygon = _cylinder_cap_polygon(inc_center, inc_u, inc_v, inc_r)
        for pn in _cylinder_prism_normals(ref_u, ref_v):
            polygon = _clip_polygon_against_plane(polygon, pn, pn.dot(ref_pos) + ref_r)

        ref_offset = ref_normal.dot(ref_pos) + ref_hh
        contacts = []
        for p in polygon:
            dist = ref_normal.dot(p) - ref_offset
            if dist <= 1e-4:
                c_pen = -dist if dist < 0.0 else 0.0
                contacts.append(Contact(body_a, body_b, p, best_axis, c_pen))
        contacts = _deduplicate_contacts(contacts)
        if contacts:
            return _reduce_manifold(contacts)

    if align_a > 0.98 and align_b < 0.05:
        rad_b = -best_axis - axis_b * axis_b.dot(-best_axis)
        rad_len = sqrt(rad_b.length_squared())
        rad_off = (rad_b / rad_len) * rb_val if rad_len > EPSILON else Vector3(0.0, 0.0, 0.0)
        seg = (b0 + rad_off, b1 + rad_off)
        u_a, v_a = _cylinder_local_basis(body_a.orientation)
        for pn in _cylinder_prism_normals(u_a, v_a):
            seg = _clip_segment_against_plane(seg[0], seg[1], pn, pn.dot(pos_a) + ra_val)
            if seg is None:
                break
        if seg is not None:
            ref_offset = best_axis.dot(pos_a) + hha
            contacts = []
            for p in seg:
                dist = best_axis.dot(p) - ref_offset
                if dist <= 1e-4:
                    c_pen = -dist if dist < 0.0 else 0.0
                    contacts.append(Contact(body_a, body_b, p, best_axis, c_pen))
            contacts = _deduplicate_contacts(contacts)
            if contacts:
                return contacts

    if align_b > 0.98 and align_a < 0.05:
        rad_a = best_axis - axis_a * axis_a.dot(best_axis)
        rad_len = sqrt(rad_a.length_squared())
        rad_off = (rad_a / rad_len) * ra_val if rad_len > EPSILON else Vector3(0.0, 0.0, 0.0)
        seg = (a0 + rad_off, a1 + rad_off)
        u_b, v_b = _cylinder_local_basis(body_b.orientation)
        for pn in _cylinder_prism_normals(u_b, v_b):
            seg = _clip_segment_against_plane(seg[0], seg[1], pn, pn.dot(pos_b) + rb_val)
            if seg is None:
                break
        if seg is not None:
            ref_normal = -best_axis
            ref_offset = ref_normal.dot(pos_b) + hhb
            contacts = []
            for p in seg:
                dist = ref_normal.dot(p) - ref_offset
                if dist <= 1e-4:
                    c_pen = -dist if dist < 0.0 else 0.0
                    contacts.append(Contact(body_a, body_b, p, best_axis, c_pen))
            contacts = _deduplicate_contacts(contacts)
            if contacts:
                return contacts

    if align_a < 0.05 and align_b < 0.05:
        rad_a = best_axis - axis_a * axis_a.dot(best_axis)
        len_a = sqrt(rad_a.length_squared())
        off_a = (rad_a / len_a) * ra_val if len_a > EPSILON else Vector3(0.0, 0.0, 0.0)
        rad_b = -best_axis - axis_b * axis_b.dot(-best_axis)
        len_b = sqrt(rad_b.length_squared())
        off_b = (rad_b / len_b) * rb_val if len_b > EPSILON else Vector3(0.0, 0.0, 0.0)

        if abs_val(axis_a.dot(axis_b)) > 0.98:
            t_b0 = (b0 - pos_a).dot(axis_a)
            t_b1 = (b1 - pos_a).dot(axis_a)
            lo_b = t_b0 if t_b0 < t_b1 else t_b1
            hi_b = t_b1 if t_b0 < t_b1 else t_b0
            lo = -hha if -hha > lo_b else lo_b
            hi = hha if hha < hi_b else hi_b
            if lo <= hi + 1e-4:
                p1 = pos_a + axis_a * lo + off_a - best_axis * (pen * 0.5)
                p2 = pos_a + axis_a * hi + off_a - best_axis * (pen * 0.5)
                if (p2 - p1).length_squared() > 1e-6:
                    return [
                        Contact(body_a, body_b, p1, best_axis, pen),
                        Contact(body_a, body_b, p2, best_axis, pen),
                    ]
                return [Contact(body_a, body_b, p1, best_axis, pen)]

        c1, c2 = _closest_points_segments(a0 + off_a, a1 + off_a, b0 + off_b, b1 + off_b)
        return [Contact(body_a, body_b, (c1 + c2) * 0.5, best_axis, pen)]

    p_a = _cylinder_support(pos_a, axis_a, ra_val, hha, best_axis)
    p_b = _cylinder_support(pos_b, axis_b, rb_val, hhb, -best_axis)

    if align_a < 0.05:
        rad_a = best_axis - axis_a * axis_a.dot(best_axis)
        len_a = sqrt(rad_a.length_squared())
        off_a = (rad_a / len_a) * ra_val if len_a > EPSILON else Vector3(0.0, 0.0, 0.0)
        p_a = _closest_point_on_segment(p_b, a0 + off_a, a1 + off_a)
    elif align_b < 0.05:
        rad_b = -best_axis - axis_b * axis_b.dot(-best_axis)
        len_b = sqrt(rad_b.length_squared())
        off_b = (rad_b / len_b) * rb_val if len_b > EPSILON else Vector3(0.0, 0.0, 0.0)
        p_b = _closest_point_on_segment(p_a, b0 + off_b, b1 + off_b)

    return [Contact(body_a, body_b, (p_a + p_b) * 0.5, best_axis, pen)]
