from fractions import Fraction as Fr
import matplotlib.pyplot as plt
import math

def fs(v):
    if v.denominator == 1:
        return str(v.numerator)
    return "%d/%d" % (v.numerator, v.denominator)

def print_table(T, basis, names, title):
    print(title)
    print("%-6s" % "базис" + "".join("%8s" % nm for nm in names) + "%8s" % "b")
    for i in range(len(T) - 1):
        print("%-6s" % names[basis[i]] + "".join("%8s" % fs(v) for v in T[i]))
    print("%-6s" % "Z" + "".join("%8s" % fs(v) for v in T[-1]))

def vertex_of(T, basis, n):
    x = [Fr(0)]*n
    for i in range(len(basis)):
        if basis[i] < n:
            x[basis[i]] = T[i][-1]
    return x


# перерасчёт Гаусса-Жордана
def pivot(T, r, c):
    p = T[r][c]
    T[r] = [v/p for v in T[r]]
    for i in range(len(T)):
        if i != r and T[i][c] != 0:
            f = T[i][c]
            T[i] = [a - f*q for a, q in zip(T[i], T[r])]


# цикл симплекс-метода
def simplex_core(T, basis, names, n, nallow, rule, title):
    m = len(basis)
    steps = []
    path = []
    k = 0
    while True:
        print_table(T, basis, names, "%s, таблица %d" % (title, k))
        v = vertex_of(T, basis, n)
        Z = T[-1][-1]
        print("  вершина (%s; %s), Z = %s" % (fs(v[0]), fs(v[1]), fs(Z)))
        path.append((v[0], v[1], Z))
        neg = [j for j in range(nallow) if T[-1][j] < 0]
        if len(neg) == 0:
            print("  в строке Z нет отрицательных -> ОПТИМУМ\n")
            return "optimal", steps, path
        if rule == "dantzig":
            col = min(neg, key=lambda j: (T[-1][j], j))
        else:
            col = min(neg)
        rows = [i for i in range(m) if T[i][col] > 0]
        if len(rows) == 0:
            print("  в столбце %s нет положительных -> Z НЕОГРАНИЧЕНА\n" % names[col])
            return "unbounded", steps, path
        ratios = [T[i][-1]/T[i][col] for i in rows]
        rmin = min(ratios)
        cand = [rows[t] for t in range(len(rows)) if ratios[t] == rmin]
        if len(cand) > 1:
            print("  ничья в отношениях (вырожденная вершина)")
        if rule == "dantzig":
            row = min(cand)
        else:
            row = min(cand, key=lambda i: basis[i])
        txt = ", ".join("%s: %s/(%s)=%s" % (names[basis[i]], fs(T[i][-1]), fs(T[i][col]), fs(T[i][-1]/T[i][col])) for i in rows)
        print("  вводим %s (%s), отношения [%s], выводим %s, ведущий элемент %s"
              % (names[col], fs(T[-1][col]), txt, names[basis[row]], fs(T[row][col])))
        steps.append([k, (v[0], v[1]), Z, names[col], names[basis[row]], T[row][col]])
        pivot(T, row, col)
        basis[row] = col
        k = k + 1
        print()


def print_protocol(steps, path):
    print("Протокол переходов:")
    print(" k  вершина      Z    вводим  выводим  элемент")
    for s in steps:
        print("%2d  (%s; %s)  %s  %6s  %6s  %6s" % (s[0], fs(s[1][0]), fs(s[1][1]), fs(s[2]), s[3], s[4], fs(s[5])))
    last = path[-1]
    print("итог: вершина (%s; %s), Z = %s; переходов: %d" % (fs(last[0]), fs(last[1]), fs(last[2]), len(steps)))


# перебор вершин
def enumerate_vertices(walls):
    res = []
    for i in range(len(walls)):
        for j in range(i + 1, len(walls)):
            a1, a2, b1, n1 = walls[i]
            c1, c2, b2, n2 = walls[j]
            det = a1*c2 - a2*c1
            if det == 0:
                continue
            x1 = (b1*c2 - a2*b2)/det
            x2 = (a1*b2 - b1*c1)/det
            ok = True
            for w in walls:
                if w[0]*x1 + w[1]*x2 > w[2]:
                    ok = False
            if ok and (x1, x2) not in [(r[0], r[1]) for r in res]:
                act = [w[3] for w in walls if w[0]*x1 + w[1]*x2 == w[2]]
                res.append((x1, x2, act))
    return res


def sort_polygon(pts):
    cx = sum(float(p[0]) for p in pts)/len(pts)
    cy = sum(float(p[1]) for p in pts)/len(pts)
    return sorted(pts, key=lambda p: math.atan2(float(p[1]) - cy, float(p[0]) - cx))


def arrows(ax, pts, color, style, label, lw=2):
    xs = [float(p[0]) for p in pts]
    ys = [float(p[1]) for p in pts]
    ax.plot(xs, ys, "o", color=color, ms=6)
    ax.plot([], [], style, color=color, lw=lw, label=label)
    for i in range(len(pts) - 1):
        ax.annotate("", xy=(xs[i + 1], ys[i + 1]), xytext=(xs[i], ys[i]),
                    arrowprops=dict(arrowstyle="->", color=color, lw=lw, ls=("--" if style == "--" else "-")))


# ЧАСТЬ 2
n = 2
names = ["x1", "x2", "s1", "s2", "s3", "a1"]
print("=" * 70)
print("1. Каноническая форма")
print("=" * 70)
print("W = x1 + 3x2 -> min   <=>   Z = -W = -x1 - 3x2 -> max")
print("x1 + 2x2 - s1 + a1 = 6   (>=: s1 - избыток, a1 - искусственная)")
print("x1 + s2 = 7,   x2 + s3 = 3,   всё >= 0")
print("Базис {a1, s2, s3} = (6; 7; 3), начало координат НЕ допустимо (s1 = -6)\n")

# перебор вершин
print("=" * 70)
print("2. Вершины области Omega и значения W (контроль)")
print("=" * 70)
walls = [(Fr(-1), Fr(-2), Fr(-6), "x1+2x2=6"), (Fr(1), Fr(0), Fr(7), "x1=7"), (Fr(0), Fr(1), Fr(3), "x2=3"),
         (Fr(-1), Fr(0), Fr(0), "x1=0"), (Fr(0), Fr(-1), Fr(0), "x2=0")]
verts = enumerate_vertices(walls)
print("вершина      активные стены        W = x1 + 3x2")
best = None
for v in verts:
    Wv = v[0] + 3*v[1]
    print("(%s; %s)    %-20s %s" % (fs(v[0]), fs(v[1]), ", ".join(v[2]), fs(Wv)))
    if best is None or Wv < best[0]:
        best = (Wv, v)
print("Минимум перебором: W = %s в (%s; %s)\n" % (fs(best[0]), fs(best[1][0]), fs(best[1][1])))

# фаза 1
print("=" * 70)
print("3. Фаза 1: минимизируем a1, то есть максимизируем -a1")
print("=" * 70)
T = [[Fr(1), Fr(2), Fr(-1), Fr(0), Fr(0), Fr(1), Fr(6)],
     [Fr(1), Fr(0), Fr(0), Fr(1), Fr(0), Fr(0), Fr(7)],
     [Fr(0), Fr(1), Fr(0), Fr(0), Fr(1), Fr(0), Fr(3)],
     [Fr(0), Fr(0), Fr(0), Fr(0), Fr(0), Fr(1), Fr(0)]]
basis = [5, 3, 4]
# a1 базисная
T[3] = [a - 1*q for a, q in zip(T[3], T[0])]
st1, steps1, path1 = simplex_core(T, basis, names, n, 5, "dantzig", "Фаза 1")
print_protocol(steps1, path1)
if T[3][-1] != 0 or 5 in basis:
    print("Фаза 1 не довела a1 до нуля -> область пуста (или a1 осталась в базисе)")
    raise SystemExit
print("a1 вышла из базиса, -a1 = 0: допустимая вершина найдена (%s; %s)\n" % (fs(vertex_of(T, basis, n)[0]), fs(vertex_of(T, basis, n)[1])))

# фаза 2
print("=" * 70)
print("4. Фаза 2: настоящая цель Z = -x1 - 3x2 -> max (a1 в базис не входит)")
print("=" * 70)
T[3] = [Fr(1), Fr(3), Fr(0), Fr(0), Fr(0), Fr(0), Fr(0)]
for i in range(3):
    j = basis[i]
    if T[3][j] != 0:
        f = T[3][j]
        T[3] = [a - f*q for a, q in zip(T[3], T[i])]
st2, steps2, path2 = simplex_core(T, basis, names, n, 5, "dantzig", "Фаза 2")
print_protocol(steps2, path2)
xs = vertex_of(T, basis, n)
Wopt = -T[3][-1]
print("x* = (%s; %s), W* = -Z* = %s, проверка W = x1 + 3x2 = %s" % (fs(xs[0]), fs(xs[1]), fs(Wopt), fs(xs[0] + 3*xs[1])))
print("Совпадает с перебором вершин: %s" % str(Wopt == best[0]))
print("Строка Z под s1 равна %s: если потребовать x1 + 2x2 >= 7 вместо 6, W вырастет на %s" % (fs(T[3][2]), fs(T[3][2])))
print("Переходов: фаза 1 - %d, фаза 2 - %d" % (len(steps1), len(steps2)))


#ГРАФИК
poly = sort_polygon([(v[0], v[1]) for v in verts])
fig, ax = plt.subplots(figsize=(8, 7))
ax.fill([float(p[0]) for p in poly], [float(p[1]) for p in poly], color="#c8f0c8", alpha=0.6, label="область Omega")
ax.plot([float(p[0]) for p in poly] + [float(poly[0][0])], [float(p[1]) for p in poly] + [float(poly[0][1])], "g-", lw=2)
xx = [-1, 10]
for v in verts:
    Wv = v[0] + 3*v[1]
    ax.plot(float(v[0]), float(v[1]), "ko")
    ax.annotate("(%s; %s)  W=%s" % (fs(v[0]), fs(v[1]), fs(Wv)), (float(v[0]), float(v[1])), textcoords="offset points", xytext=(8, 6), fontsize=9)
    ax.plot(xx, [(float(Wv) - t)/3 for t in xx], "--", color="gray", lw=0.8)
ax.plot(xx, [(float(best[0]) - t)/3 for t in xx], "r-", lw=2, label="W = 6 (минимум)")
ax.plot(float(best[1][0]), float(best[1][1]), "r*", ms=16, label="оптимум (6; 0)")
pts = [(Fr(0), Fr(0))] + [(p[0], p[1]) for p in path1[1:]] + [(p[0], p[1]) for p in path2[1:]]
arrows(ax, pts, "blue", "-", "путь: старт (0; 0) вне Omega -> фаза 1 -> фаза 2", 2)
ax.annotate("", xy=(1.6, 0.4), xytext=(0.6, 0.0), arrowprops=dict(arrowstyle="->", color="orange", lw=2))
ax.text(1.0, 0.6, "gradW = (1; 3)", color="darkorange")
ax.set_xlim(-1, 9)
ax.set_ylim(-1, 5)
ax.set_aspect("equal")
ax.set_xlabel("x1")
ax.set_ylabel("x2")
ax.set_title("Часть 2: W = x1 + 3x2 -> min, двухфазный метод")
ax.grid(alpha=0.3)
ax.legend(loc="upper right", fontsize=8)
fig.savefig("lr13b_region.png", dpi=130)
print("\nГрафик сохранён: lr13b_region.png")
plt.show()
