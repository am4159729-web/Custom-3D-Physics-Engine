def sqrt(x: float) -> float:
    """Computes the square root of x using Newton's Method."""
    if x < 0.0:
        raise ValueError("Cannot take square root of a negative number")
    if x == 0.0:
        return 0.0

    guess = x if x >= 1.0 else 1.0
    for _ in range(60):
        next_guess = 0.5 * (guess + x / guess)
        if abs(next_guess - guess) <= 1e-12 * next_guess:
            return next_guess
        guess = next_guess
    return guess


class Vector3:
    def __init__(self, x: float = 0.0, y: float = 0.0, z: float = 0.0):
        self.x = float(x)
        self.y = float(y)
        self.z = float(z)

    def __repr__(self) -> str:
        return f"Vector3({self.x}, {self.y}, {self.z})"

    def __str__(self) -> str:
        return f"({self.x:.3f}, {self.y:.3f}, {self.z:.3f})"

    def copy(self) -> 'Vector3':
        return Vector3(self.x, self.y, self.z)

    def __add__(self, other: 'Vector3') -> 'Vector3':
        return Vector3(self.x + other.x, self.y + other.y, self.z + other.z)

    def __sub__(self, other: 'Vector3') -> 'Vector3':
        return Vector3(self.x - other.x, self.y - other.y, self.z - other.z)

    def __neg__(self) -> 'Vector3':
        return Vector3(-self.x, -self.y, -self.z)

    def __mul__(self, scalar: float | int) -> 'Vector3':
        s = float(scalar)
        return Vector3(self.x * s, self.y * s, self.z * s)

    def __rmul__(self, scalar: float | int) -> 'Vector3':
        return self.__mul__(scalar)

    def __truediv__(self, scalar: float | int) -> 'Vector3':
        s = float(scalar)
        if abs(s) < 1e-9:
            raise ZeroDivisionError("Cannot divide Vector3 by zero")
        return Vector3(self.x / s, self.y / s, self.z / s)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Vector3):
            return False
        return (
            abs(self.x - other.x) < 1e-9
            and abs(self.y - other.y) < 1e-9
            and abs(self.z - other.z) < 1e-9
        )

    def dot(self, other: 'Vector3') -> float:
        return self.x * other.x + self.y * other.y + self.z * other.z

    def cross(self, other: 'Vector3') -> 'Vector3':
        return Vector3(
            self.y * other.z - self.z * other.y,
            self.z * other.x - self.x * other.z,
            self.x * other.y - self.y * other.x,
        )

    def length_squared(self) -> float:
        return self.x * self.x + self.y * self.y + self.z * self.z

    def length(self) -> float:
        return sqrt(self.length_squared())

    def normalized(self) -> 'Vector3':
        mag = self.length()
        if mag < 1e-9:
            return Vector3(0.0, 0.0, 0.0)
        return self / mag

    @staticmethod
    def zero() -> 'Vector3':
        return Vector3(0.0, 0.0, 0.0)

    @staticmethod
    def up() -> 'Vector3':
        return Vector3(0.0, 1.0, 0.0)

    @staticmethod
    def right() -> 'Vector3':
        return Vector3(1.0, 0.0, 0.0)

    @staticmethod
    def forward() -> 'Vector3':
        return Vector3(0.0, 0.0, 1.0)
