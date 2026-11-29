
PI = 3.141592653589793
TWO_PI = 6.283185307179586
HALF_PI = 1.5707963267948966
E = 2.718281828459045
LN2 = 0.6931471805599453
LN10 = 2.302585092994046
SQRT2 = 1.4142135623730951
SQRT3 = 1.7320508075688772
PHI = 1.618033988749895          
EPSILON = 1e-9
INF = float("inf")


def abs_val(x: float) -> float:
    return -x if x < 0.0 else x


def sign(x: float) -> float:
    if x > 0.0:
        return 1.0
    if x < 0.0:
        return -1.0
    return 0.0


def clamp(x: float, min_val: float, max_val: float) -> float:
    if x < min_val:
        return min_val
    if x > max_val:
        return max_val
    return x


def is_close(a: float, b: float, tol: float = EPSILON) -> bool:
    return abs_val(a - b) <= tol


def sqrt(x: float) -> float:
    """Square root using Newton's Method."""
    if x < 0.0:
        raise ValueError("Cannot take square root of a negative number")
    if x == 0.0:
        return 0.0

    guess = x if x >= 1.0 else 1.0
    for _ in range(100):
        next_guess = 0.5 * (guess + x / guess)
        if abs_val(next_guess - guess) <= 1e-13 * next_guess:
            return next_guess
        guess = next_guess
    return guess


def inv_sqrt(x: float) -> float:
    """Reciprocal square root: 1 / sqrt(x)."""
    if x <= 0.0:
        raise ValueError("inv_sqrt requires a positive number")
    return 1.0 / sqrt(x)


def deg_to_rad(degrees: float) -> float:
    return degrees * (PI / 180.0)


def rad_to_deg(radians: float) -> float:
    return radians * (180.0 / PI)


def wrap_angle(radians: float) -> float:
    """Wraps any angle in radians into [-PI, PI]."""
    return (radians + PI) % TWO_PI - PI


def sin(x: float) -> float:
    """Sine via Taylor series after range reduction."""
    x = wrap_angle(x)
    term = x
    total = x
    x2 = x * x
    for n in range(1, 14):
        term *= -x2 / ((2 * n) * (2 * n + 1))
        total += term
    return total


def cos(x: float) -> float:
    """Cosine via Taylor series after range reduction."""
    x = wrap_angle(x)
    term = 1.0
    total = 1.0
    x2 = x * x
    for n in range(1, 14):
        term *= -x2 / ((2 * n - 1) * (2 * n))
        total += term
    return total


def tan(x: float) -> float:
    c = cos(x)
    if abs_val(c) < 1e-12:
        raise ZeroDivisionError("tan(x) is undefined near odd multiples of PI/2")
    return sin(x) / c


def atan(x: float) -> float:
    """Arctangent using range reduction to |u| <= 2 - sqrt(3) + Taylor series."""
    if x < 0.0:
        return -atan(-x)
    if x > 1.0:
        return HALF_PI - atan(1.0 / x)

  
    offset = 0.0
    if x > 0.2679491924311227:  
        x = (x * SQRT3 - 1.0) / (x + SQRT3)
        offset = PI / 6.0

    x2 = x * x
    term = x
    total = x
    for n in range(1, 15):
        term *= -x2
        total += term / (2 * n + 1)
    return offset + total


def atan2(y: float, x: float) -> float:
    """Quadrant-aware arctangent returning an angle in [-PI, PI]."""
    if x > 0.0:
        return atan(y / x)
    if x < 0.0:
        return atan(y / x) + PI if y >= 0.0 else atan(y / x) - PI
    if y > 0.0:
        return HALF_PI
    if y < 0.0:
        return -HALF_PI
    return 0.0


def asin(x: float) -> float:
    x = clamp(x, -1.0, 1.0)
    return atan2(x, sqrt(1.0 - x * x))


def acos(x: float) -> float:
    return HALF_PI - asin(x)


def lerp(a: float, b: float, t: float) -> float:
    """Linear interpolation between a and b."""
    return a + (b - a) * t


def floor(x: float) -> int:
    i = int(x)
    return i - 1 if x < i else i


def ceil(x: float) -> int:
    i = int(x)
    return i + 1 if x > i else i


def fract(x: float) -> float:
    """Returns the fractional part of x in [0, 1)."""
    return x - floor(x)


def inverse_lerp(a: float, b: float, value: float) -> float:
    """Finds where value sits between a and b (returns t)."""
    if abs_val(b - a) < EPSILON:
        return 0.0
    return (value - a) / (b - a)


def remap(value: float, in_min: float, in_max: float, out_min: float, out_max: float) -> float:
    """Maps a value from one range to another."""
    t = inverse_lerp(in_min, in_max, value)
    return lerp(out_min, out_max, t)


def smoothstep(edge0: float, edge1: float, x: float) -> float:
    """Smooth S-curve transition (used in graphics, shaders, and animation)."""
    t = clamp(inverse_lerp(edge0, edge1, x), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def smootherstep(edge0: float, edge1: float, x: float) -> float:
    """Ken Perlin's smoother S-curve with zero 1st and 2nd derivatives at edges."""
    t = clamp(inverse_lerp(edge0, edge1, x), 0.0, 1.0)
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0)


def cbrt(x: float) -> float:
    """Cube root using Newton's Method."""
    if x == 0.0:
        return 0.0
    neg = x < 0.0
    val = -x if neg else x
    guess = val if val >= 1.0 else 1.0
    for _ in range(100):
        next_guess = (2.0 * guess + val / (guess * guess)) / 3.0
        if abs_val(next_guess - guess) <= 1e-13 * next_guess:
            return -next_guess if neg else next_guess
        guess = next_guess
    return -guess if neg else guess


def exp(x: float) -> float:
    """Computes e^x via base-2 range reduction and Taylor series."""
    if x > 709.0:
        return INF
    if x < -708.0:
        return 0.0

    k = floor(x / LN2 + 0.5)
    r = x - k * LN2

    term = 1.0
    total = 1.0
    for n in range(1, 20):
        term *= r / n
        total += term

    if k >= 0:
        return total * (2.0 ** k)
    return total / (2.0 ** (-k))


def ln(x: float) -> float:
    """Natural logarithm using range reduction to [1/sqrt(2), sqrt(2)]."""
    if x <= 0.0:
        raise ValueError("Logarithm is undefined for zero or negative numbers")

    k = 0
    m = float(x)
    while m > SQRT2:
        m *= 0.5
        k += 1
    while m < 1.0 / SQRT2:
        m *= 2.0
        k -= 1

    y = (m - 1.0) / (m + 1.0)
    y2 = y * y
    term = y
    total = y
    for n in range(1, 18):
        term *= y2
        total += term / (2 * n + 1)

    return 2.0 * total + k * LN2


def log10(x: float) -> float:
    return ln(x) / LN10


def log(x: float, base: float = E) -> float:
    return ln(x) / ln(base)


def pow_val(base: float, exponent: float) -> float:
    """Raises base to exponent (handles integers by squaring, floats via exp/ln)."""
    if exponent == 0.0:
        return 1.0
    if base == 0.0:
        if exponent < 0.0:
            raise ZeroDivisionError("Cannot raise zero to a negative power")
        return 0.0

    if int(exponent) == exponent:
        n = int(exponent)
        if n < 0:
            base = 1.0 / base
            n = -n
        result = 1.0
        while n > 0:
            if n % 2 == 1:
                result *= base
            base *= base
            n //= 2
        return result

    if base < 0.0:
        raise ValueError("Cannot raise a negative number to a fractional power")
    return exp(exponent * ln(base))


def sinh(x: float) -> float:
    ex = exp(x)
    return 0.5 * (ex - 1.0 / ex)


def cosh(x: float) -> float:
    ex = exp(x)
    return 0.5 * (ex + 1.0 / ex)


def tanh(x: float) -> float:
    if x > 20.0:
        return 1.0
    if x < -20.0:
        return -1.0
    e2x = exp(2.0 * x)
    return (e2x - 1.0) / (e2x + 1.0)


def hypot(x: float, y: float) -> float:
    return sqrt(x * x + y * y)


def factorial(n: int) -> int:
    if n < 0:
        raise ValueError("Factorial is undefined for negative integers")
    result = 1
    for i in range(2, n + 1):
        result *= i
    return result


def gcd(a: int, b: int) -> int:
    """Greatest common divisor via the Euclidean algorithm."""
    a = int(abs_val(a))
    b = int(abs_val(b))
    while b != 0:
        a, b = b, a % b
    return a


def lcm(a: int, b: int) -> int:
    """Least common multiple."""
    if a == 0 or b == 0:
        return 0
    return int(abs_val(a * b)) // gcd(a, b)
