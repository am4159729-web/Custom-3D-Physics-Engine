from engine import (
    Vector3,
    Quaternion,
    Sphere,
    Box,
    Plane,
    RigidBody,
    PhysicsWorld,
    math_utils
)


world = PhysicsWorld(gravity=Vector3(0.0, -9.81, 0.0), substeps=4)

ground = RigidBody(
    shape=Plane(Vector3.up(), 0.0),
    is_static=True,
    restitution=0.6
)
world.add_body(ground)

ball = RigidBody(
    shape=Sphere(radius=0.5),
    mass=1.0,
    position=Vector3(0.0, 5.0, 0.0),
    restitution=0.75
)
world.add_body(ball)

crate = RigidBody(
    shape=Box.from_dimensions(1.0, 1.0, 1.0),
    mass=2.0,
    position=Vector3(2.0, 3.0, 0.0),
    orientation=Quaternion.from_euler(0.2, 0.0, 0.3),
    restitution=0.2
)
world.add_body(crate)

dt = 1.0 / 60.0
for frame in range(181):
    contacts = world.step(dt)
    if frame % 15 == 0:
        print(
            f"t={world.time:4.2f}s | "
            f"ball={ball.position} | "
            f"crate={crate.position} | "
            f"contacts={len(contacts)}"
        )
