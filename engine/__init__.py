from engine import Vector3, Matrix3, Quaternion, math_utils

axis = Vector3.up()
angle = math_utils.HALF_PI  # 90 degrees

q = Quaternion.from_axis_angle(axis, angle)
m = Matrix3.from_axis_angle(axis, angle)
v = Vector3(1, 0, 0)

print("Quaternion * v:", q * v)             
print("Matrix3 * v:   ", m * v)              
print("Matrices match:", q.to_matrix3() == m) 
