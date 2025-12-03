import numpy as np
from PIL import Image
import math

def barycentric_coordinates(x0, y0, x1, y1, x2, y2, x, y):
    lambda0 = ((x - x2) * (y1 - y2) - (x1 - x2) * (y - y2)) / ((x0 - x2) * (y1 - y2) - (x1 - x2) * (y0 - y2))
    lambda1 = ((x0 - x2) * (y - y2) - (x - x2) * (y0 - y2)) / ((x0 - x2) * (y1 - y2) - (x1 - x2) * (y0 - y2))
    lambda2 = 1.0 - lambda0 - lambda1
    return lambda0, lambda1, lambda2

def load_obj(file):
    verts, poly = [], []
    with open(file, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if parts[0] == 'v':
                verts.append([float(parts[1]), float(parts[2]), float(parts[3])])
            elif parts[0] == 'f':
                face = [int(p.split('/')[0]) - 1 for p in parts[1:]]
                poly.append(face)
    return verts, poly

def normal(v0, v1, v2):
    v0, v1, v2 = np.array(v0), np.array(v1), np.array(v2)
    n = np.cross(v1 - v0, v2 - v0)
    norm = np.linalg.norm(n)
    return n / norm

# Поворот модели 
def rotate_model(verts):
    a = math.radians(30)
    b = math.radians(230)
    c = math.radians(180)

    Rx = np.array([[1, 0, 0],[0, math.cos(a), math.sin(a)],[0, -math.sin(a), math.cos(a)]])
    Ry = np.array([[math.cos(b), 0, math.sin(b)],[0, 1, 0],[-math.sin(b), 0, math.cos(b)]])
    Rz = np.array([[math.cos(c), math.sin(c), 0],[-math.sin(c), math.cos(c), 0],[0, 0, 1]])
    
    rotated = []
    for v in verts:
        v = np.array(v)
        v = Rz @ v
        v = Ry @ v
        v = Rx @ v
        v += np.array([0.04, 0.06, 0.3])  # сдвиг
        rotated.append(v)
    return rotated

Width, Height = 1000, 1000
Scale = 2000       
X_center = 250
Y_center = 250

# Инициализация 
image = np.full((Height, Width, 3), 255, dtype=np.uint8)
zbuf = np.full((Height, Width), np.inf, dtype=np.float32)

verts, poly = load_obj("model_1.obj")
rotated_verts = rotate_model(verts)

# Основной цикл по граням 
for f in poly:
    i0, i1, i2 = f[0], f[1], f[2]
    v0 = rotated_verts[i0]
    v1 = rotated_verts[i1]
    v2 = rotated_verts[i2]

    n = normal(v0, v1, v2)
    if n[2] >= 0:
        continue

    # Пропускаем грани за камерой
    if v0[2] <= 0 or v1[2] <= 0 or v2[2] <= 0:
        continue

    # Перспективная Проекция
    x0 = Scale * v0[0] / v0[2] + X_center
    y0 = Scale * v0[1] / v0[2] + Y_center
    x1 = Scale * v1[0] / v1[2] + X_center
    y1 = Scale * v1[1] / v1[2] + Y_center
    x2 = Scale * v2[0] / v2[2] + X_center
    y2 = Scale * v2[1] / v2[2] + Y_center
    z0, z1, z2 = v0[2], v1[2], v2[2]

    # Прямоугольник
    xmin = max(0, int((min(x0, x1, x2))))
    xmax = min(Width - 1, int((max(x0, x1, x2))))
    ymin = max(0, int((min(y0, y1, y2))))
    ymax = min(Height - 1, int((max(y0, y1, y2))))

    # Освещение
    color_val = int(-n[2] * 255)
    color = (color_val, 0, 0)

    # Растеризация
    for y in range(ymin, ymax + 1):
        for x in range(xmin, xmax + 1):
            lam0, lam1, lam2 = barycentric_coordinates(x0, y0, x1, y1, x2, y2, x, y)
            if lam0 >= 0 and lam1 >= 0 and lam2 >= 0:
                z = lam0 * z0 + lam1 * z1 + lam2 * z2
                if z < zbuf[y, x]:
                    zbuf[y, x] = z
                    image[y, x] = color

img = Image.fromarray(image, 'RGB')
img.save("lab3_bunny_3.png")