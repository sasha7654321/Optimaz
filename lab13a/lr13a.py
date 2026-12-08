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


# ЧАСТЬ 1
c = [5, 9]
A = [[1, 0], [0, 1], [1, 1]]
b = [3, 6, 7]
n = 2
m = 3
names = ["x1", "x2", "s1", "s2", "s3"]

print("=" * 70)
print("1. Каноническая форма")
print("=" * 70)
print("Z = 5x1 + 9x2 -> max")
print("x1 + s1 = 3,  x2 + s2 = 6,  x1 + x2 + s3 = 7,  x, s >= 0")
print("Старт: x = (0; 0), s = (3; 6; 7), Z = 0\n")

def build_table():
    T = []
    for i in range(m):
        row = [Fr(v) for v in A[i]] + [Fr(int(i == j)) for j in range(m)] + [Fr(b[i])]
        T.append(row)
    T.append([-Fr(v) for v in c] + [Fr(0)]*m + [Fr(0)])
    return T

#  2. перебор вершин
print("=" * 70)
print("2. Вершины области Omega и значения Z")
print("=" * 70)
walls = [(Fr(1), Fr(0), Fr(3), "x1=3"), (Fr(0), Fr(1), Fr(6), "x2=6"), (Fr(1), Fr(1), Fr(7), "x1+x2=7"),
         (Fr(-1), Fr(0), Fr(0), "x1=0"), (Fr(0), Fr(-1), Fr(0), "x2=0")]
verts = enumerate_vertices(walls)
print("вершина      активные стены        Z = 5x1 + 9x2")
best = None
for v in verts:
    Zv = 5*v[0] + 9*v[1]
    print("(%s; %s)    %-20s %s" % (fs(v[0]), fs(v[1]), ", ".join(v[2]), fs(Zv)))
    if best is None or Zv > best[0]:
        best = (Zv, v)
print("Максимум перебором: Z = %s в (%s; %s)\n" % (fs(best[0]), fs(best[1][0]), fs(best[1][1])))

# 3. симплекс, правило Данцига
print("=" * 70)
print("3. Симплекс-метод, правило Данцига")
print("=" * 70)
T = build_table()
basis = [n + i for i in range(m)]
st, steps_d, path_d = simplex_core(T, basis, names, n, n + m, "dantzig", "Данциг")
print_protocol(steps_d, path_d)
xs = vertex_of(T, basis, n)
Zs = T[-1][-1]
y = T[-1][n:n + m]
print("x* = (%s; %s), Z* = %s, 5*x1 + 9*x2 = %s" % (fs(xs[0]), fs(xs[1]), fs(Zs), fs(5*xs[0] + 9*xs[1])))
sl = [T[basis.index(n + i)][-1] if (n + i) in basis else Fr(0) for i in range(m)]
print("дополнительные s = (%s)" % ", ".join(fs(v) for v in sl))
zeros_under_nonbasic = [names[j] for j in range(n + m) if j not in basis and T[-1][j] == 0]
print("Контроль: переходов = %d (ожидается 2); нули в Z-строке под небазисными: %s; b нигде не 0: %s"
      % (len(steps_d), str(zeros_under_nonbasic), all(T[i][-1] != 0 for i in range(m))))

# 4. правило Бленда
print("\n" + "=" * 70)
print("4. То же правилом Бленда")
print("=" * 70)
T2 = build_table()
basis2 = [n + i for i in range(m)]
st2, steps_b, path_b = simplex_core(T2, basis2, names, n, n + m, "bland", "Бленд")
print_protocol(steps_b, path_b)
xb = vertex_of(T2, basis2, n)
print("x* = (%s; %s), Z* = %s - тот же ответ, переходов: Данциг %d, Бленд %d"
      % (fs(xb[0]), fs(xb[1]), fs(T2[-1][-1]), len(steps_d), len(steps_b)))

# 5. теневые цены, условия Куна-Таккера, двойственная задача
print("\n" + "=" * 70)
print("5. Теневые цены и двойственная задача")
print("=" * 70)
print("Строка Z под s1, s2, s3 -> y = (%s)" % ", ".join(fs(v) for v in y))
sx = [sum(y[j]*A[j][i] for j in range(m)) for i in range(n)]
print("Проверка Куна-Таккера: sum(yj * aj) = (%s; %s)  и  gradZ = c = (%d; %d)" % (fs(sx[0]), fs(sx[1]), c[0], c[1]))
print("активные стены: цех 2 (x2 <= 6) и цех 3 (x1 + x2 <= 7), y1 = 0 - цех 1 с запасом s1 = %s" % fs(sl[0]))
print("Двойственная задача: W = 3y1 + 6y2 + 7y3 -> min,  y1 + y3 >= 5,  y2 + y3 >= 9,  y >= 0")
Wd = 3*y[0] + 6*y[1] + 7*y[2]
print("при y = (%s): W = %s, y1 + y3 = %s >= 5, y2 + y3 = %s >= 9, W* = Z* : %s"
      % (", ".join(fs(v) for v in y), fs(Wd), fs(y[0] + y[2]), fs(y[1] + y[2]), str(Wd == Zs)))


# ГРАФИКИ
poly = sort_polygon([(v[0], v[1]) for v in verts])

# график 1
fig1, ax = plt.subplots(figsize=(8, 7))
ax.fill([float(p[0]) for p in poly], [float(p[1]) for p in poly], color="#c8f0c8", alpha=0.6, label="область Omega")
ax.plot([float(p[0]) for p in poly] + [float(poly[0][0])], [float(p[1]) for p in poly] + [float(poly[0][1])], "g-", lw=2)
for v in verts:
    Zv = 5*v[0] + 9*v[1]
    xv = float(v[0])
    yv = float(v[1])
    ax.plot(xv, yv, "ko")
    ax.annotate("(%s; %s)  Z=%s" % (fs(v[0]), fs(v[1]), fs(Zv)), (xv, yv), textcoords="offset points", xytext=(8, 6), fontsize=9)
    xx = [-1, 9]
    ax.plot(xx, [(float(Zv) - 5*t)/9 for t in xx], "--", color="gray", lw=0.8)
bx = float(best[1][0])
by = float(best[1][1])
ax.plot([-1, 9], [(float(best[0]) - 5*t)/9 for t in [-1, 9]], "r-", lw=2, label="Z = 59 (максимум)")
ax.plot(bx, by, "r*", ms=16, label="оптимум (1; 6)")
ax.annotate("", xy=(2.0, 2.8), xytext=(1.0, 1.0), arrowprops=dict(arrowstyle="->", color="b", lw=2))
ax.text(1.9, 1.7, "gradZ = (5; 9)", color="b")
ax.set_xlim(-1, 6)
ax.set_ylim(-1, 8)
ax.set_aspect("equal")
ax.set_xlabel("x1")
ax.set_ylabel("x2")
ax.set_title("Часть 1: область, вершины и линии уровня Z = 5x1 + 9x2")
ax.grid(alpha=0.3)
ax.legend(loc="upper right", fontsize=8)
fig1.savefig("lr13a_region.png", dpi=130)

# график 2
fig2, ax = plt.subplots(figsize=(8, 7))
ax.fill([float(p[0]) for p in poly], [float(p[1]) for p in poly], color="#c8f0c8", alpha=0.6)
ax.plot([float(p[0]) for p in poly] + [float(poly[0][0])], [float(p[1]) for p in poly] + [float(poly[0][1])], "g-", lw=2)
arrows(ax, path_d, "red", "-", "Данциг: %d перехода, Z: %s" % (len(steps_d), " -> ".join(fs(p[2]) for p in path_d)), 2.5)
arrows(ax, path_b, "blue", "--", "Бленд: %d перехода, Z: %s" % (len(steps_b), " -> ".join(fs(p[2]) for p in path_b)), 1.5)
for v in verts:
    ax.annotate("Z=%s" % fs(5*v[0] + 9*v[1]), (float(v[0]), float(v[1])), textcoords="offset points", xytext=(8, -12), fontsize=9)
ax.set_xlim(-1, 6)
ax.set_ylim(-1, 8)
ax.set_aspect("equal")
ax.set_xlabel("x1")
ax.set_ylabel("x2")
ax.set_title("Пути симплекс-метода: правило Данцига и правило Бленда")
ax.grid(alpha=0.3)
ax.legend(loc="upper right", fontsize=8)
fig2.savefig("lr13a_paths.png", dpi=130)

print("\nГрафики сохранены: lr13a_region.png, lr13a_paths.png")
plt.show()
