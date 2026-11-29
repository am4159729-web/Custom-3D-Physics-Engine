from .math_utils import sqrt, abs_val, clamp, EPSILON
from .vector3 import Vector3
from .shapes import Sphere, Box, Plane
from .rigidbody import RigidBody


class Contact:
    def __init__(
        self,
        body_a: RigidBody,
        body_b: RigidBody,
        point: Vector3,
        normal: Vector3,
        penetration: float
    ):
        self.body_a = body_a
        self.body_b = body_b
        self.point = point.copy()
        self.normal = normal.normalized()
        self.penetration = float(penetration)

    def __repr__(self) -> str:
        return f"Contact(point={self.point!r}, normal={self.normal!r}, pen={self.penetration:.4f})"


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


def collide_bodies(body_a: RigidBody, body_b: RigidBody) -> list[Contact]:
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
    if isinstance(shape_a, Box) and isinstance(shape_b, Plane):
        return _collide_box_plane(body_a, body_b)
    if isinstance(shape_a, Plane) and isinstance(shape_b, Box):
        return _collide_box_plane(body_b, body_a)
    if isinstance(shape_a, Box) and isinstance(shape_b, Box):
        return _collide_box_box(body_a, body_b)
    return []


def _collide_sphere_sphere(body_a: RigidBody, body_b: RigidBody) -> list[Contact]:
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


def _collide_sphere_plane(body_a: RigidBody, body_b: RigidBody) -> list[Contact]:
    sphere = body_a.shape
    plane = body_b.shape

    dist = plane.normal.dot(body_a.position) - plane.distance
    if dist >= sphere.radius:
        return []

    penetration = sphere.radius - dist
    normal = -plane.normal
    point = body_a.position - plane.normal * dist
    return [Contact(body_a, body_b, point, normal, penetration)]


def _collide_sphere_box(body_a: RigidBody, body_b: RigidBody) -> list[Contact]:
    sphere = body_a.shape
    box = body_b.shape
    he = box.half_extents

    local_center = body_b.world_to_local(body_a.position)
    closest_local = Vector3(
        clamp(local_center.x, -he.x, he.x),
        clamp(local_center.y, -he.y, he.y),
        clamp(local_center.z, -he.z, he.z)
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


def _collide_box_plane(body_a: RigidBody, body_b: RigidBody) -> list[Contact]:
    box = body_a.shape
    plane = body_b.shape
    vertices = box.get_world_vertices(body_a.position, body_a.orientation)

    contacts = []
    normal = -plane.normal
    for v in vertices:
        dist = plane.normal.dot(v) - plane.distance
        if dist < 0.0:
            penetration = -dist
            contacts.append(Contact(body_a, body_b, v, normal, penetration))
    return contacts


def _project_box_radius(axes: list[Vector3], extents: list[float], axis: Vector3) -> float:
    return (
        extents[0] * abs_val(axes[0].dot(axis))
        + extents[1] * abs_val(axes[1].dot(axis))
        + extents[2] * abs_val(axes[2].dot(axis))
    )


def _clip_polygon_against_plane(
    vertices: list[Vector3],
    plane_normal: Vector3,
    plane_offset: float
) -> list[Vector3]:
    if not vertices:
        return []
    output = []
    prev_v = vertices[-1]
    prev_d = plane_normal.dot(prev_v) - plane_offset
    for curr_v in vertices:
        curr_d = plane_normal.dot(curr_v) - plane_offset
        prev_in = prev_d <= 0.0
        curr_in = curr_d <= 0.0
        if curr_in:
            if not prev_in:
                denom = prev_d - curr_d
                t = prev_d / denom if abs_val(denom) > EPSILON else 0.0
                output.append(prev_v + (curr_v - prev_v) * t)
            output.append(curr_v)
        elif prev_in:
            denom = prev_d - curr_d
            t = prev_d / denom if abs_val(denom) > EPSILON else 0.0
            output.append(prev_v + (curr_v - prev_v) * t)
        prev_v = curr_v
        prev_d = curr_d
    return output


def _closest_points_segments(
    p1: Vector3,
    q1: Vector3,
    p2: Vector3,
    q2: Vector3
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


def _collide_box_box(body_a: RigidBody, body_b: RigidBody) -> list[Contact]:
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
        if overlap <= 0.0:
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
        if overlap <= 0.0:
            return []
        if overlap < min_overlap:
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
            if overlap <= 0.0:
                return []
            if overlap < min_overlap - 1e-4:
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
            inc_center + u - v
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
        return contacts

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
    return [Contact(body_a, body_b, point, best_axis, min_overlap)]
