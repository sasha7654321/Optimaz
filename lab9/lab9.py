import math
import numpy as np
import matplotlib.pyplot as plt

nF = 0      # счётчик вычислений F внутри одномерного поиска


#функции
def computeF(x1, x2):
    return 2.0*x1*x1 + 3.0*x2*x2 - 2.0*x1*x2 - 8.0*x1 - x2

def computeGrad(x1, x2):
    return 4.0*x1 - 2.0*x2 - 8.0, 6.0*x2 - 2.0*x1 - 1.0

def rosenbrockF(x1, x2):
    return (1.0 - x1)**2 + 100.0*(x2 - x1*x1)**2

def rosenbrockGrad(x1, x2):
    return -2.0*(1.0 - x1) - 400.0*x1*(x2 - x1*x1), 200.0*(x2 - x1*x1)


# одномерный поиск
def phi(F, x1, x2, d1, d2, t):
    return F(x1 + t*d1, x2 + t*d2)

def svenn(F, x1, x2, d1, d2, delta0):
    global nF
    f0 = phi(F, x1, x2, d1, d2, 0.0)
    fp = phi(F, x1, x2, d1, d2, delta0)
    nF += 2
    delta = delta0
    t_cur = delta0
    f_cur = fp
    if fp >= f0:
        fm = phi(F, x1, x2, d1, d2, -delta0)
        nF += 1
        if fm >= f0:
            return -delta0, delta0
        delta = -delta0
        t_cur = -delta0
        f_cur = fm
    t_prev = 0.0
    while True:
        delta = delta*2.0
        t_next = t_cur + delta
        f_next = phi(F, x1, x2, d1, d2, t_next)
        nF += 1
        if f_next >= f_cur:
            return min(t_prev, t_next), max(t_prev, t_next)
        t_prev = t_cur
        t_cur = t_next
        f_cur = f_next

def goldenSection(F, x1, x2, d1, d2, a, b, eps):
    global nF
    golden = (1.0 + math.sqrt(5.0))/2.0
    x_l = b - (b - a)/golden
    x_r = a + (b - a)/golden
    f_l = phi(F, x1, x2, d1, d2, x_l)
    f_r = phi(F, x1, x2, d1, d2, x_r)
    nF += 2
    while (b - a) > eps:
        if f_l < f_r:
            b = x_r
            x_r = x_l
            f_r = f_l
            x_l = b - (b - a)/golden
            f_l = phi(F, x1, x2, d1, d2, x_l)
        else:
            a = x_l
            x_l = x_r
            f_l = f_r
            x_r = a + (b - a)/golden
            f_r = phi(F, x1, x2, d1, d2, x_r)
        nF += 1
    return (a + b)/2.0

def exactLineSearch(F, x1, x2, d1, d2, delta0):
    a, b = svenn(F, x1, x2, d1, d2, delta0)
    return goldenSection(F, x1, x2, d1, d2, a, b, 1e-6)


# метод Флетчера-Ривса
# возвращает x1, x2, F, число итераций, N_F, N_grad, траекторию
def fletcherReeves(F, grad, x1, x2, eps, delta0, restart, maxIter, verbose):
    global nF
    nF = 0
    nG = 0
    n = 2
    g1, g2 = grad(x1, x2)
    nG += 1
    norm_g = math.sqrt(g1*g1 + g2*g2)
    d1 = -g1
    d2 = -g2
    Fx = F(x1, x2)
    path = [(x1, x2)]

    k = 0
    while k < maxIter:
        if norm_g <= eps:
            if verbose:
                print("%3d %11.6f %11.6f %11.6f %10.6f %10.6f %10.6f" % (k, x1, x2, Fx, g1, g2, norm_g))
            break

        h = exactLineSearch(F, x1, x2, d1, d2, delta0)
        x1_new = x1 + h*d1
        x2_new = x2 + h*d2
        F_new = F(x1_new, x2_new)
        g1_new, g2_new = grad(x1_new, x2_new)
        nG += 1
        norm_g_new = math.sqrt(g1_new*g1_new + g2_new*g2_new)

        beta = (norm_g_new*norm_g_new)/(norm_g*norm_g)
        if restart and (k + 1) % n == 0:
            beta = 0.0

        if verbose:
            print("%3d %11.6f %11.6f %11.6f %10.6f %10.6f %10.6f %10.6f %10.6f %10.6f %9.6f %12.6f"
                  % (k, x1, x2, Fx, g1, g2, norm_g, d1, d2, h, beta, F_new))

        d1_old = d1
        d2_old = d2
        d1 = -g1_new + beta*d1
        d2 = -g2_new + beta*d2

        if verbose and k == 0:
            orth = g1_new*d1_old + g2_new*d2_old
            conj = d1*(4.0*d1_old - 2.0*d2_old) + d2*(-2.0*d1_old + 6.0*d2_old)
            descent = g1_new*d1 + g2_new*d2
            print("   проверка 1: <g(1), d(0)>       = %.3e  (должно быть ~0)" % orth)
            print("   проверка 2: d(1)^T * H * d(0)  = %.3e  (должно быть ~0)" % conj)
            print("   проверка 3: <g(1), d(1)>       = %.3e  (должно быть < 0)" % descent)

        x1 = x1_new
        x2 = x2_new
        Fx = F_new
        g1 = g1_new
        g2 = g2_new
        norm_g = norm_g_new
        k += 1
        path.append((x1, x2))

    return x1, x2, Fx, k, nF, nG, path


# антиградиент
def steepestDescent(F, grad, x1, x2, eps, delta0, maxIter):
    global nF
    nF = 0
    nG = 0
    g1, g2 = grad(x1, x2)
    nG += 1
    norm_g = math.sqrt(g1*g1 + g2*g2)
    Fx = F(x1, x2)
    path = [(x1, x2)]
    k = 0
    while k < maxIter and norm_g > eps:
        d1 = -g1
        d2 = -g2
        h = exactLineSearch(F, x1, x2, d1, d2, delta0)
        x1 = x1 + h*d1
        x2 = x2 + h*d2
        Fx = F(x1, x2)
        g1, g2 = grad(x1, x2)
        nG += 1
        norm_g = math.sqrt(g1*g1 + g2*g2)
        k += 1
        path.append((x1, x2))
    return x1, x2, Fx, k, nF, nG, path


def printRow(name, r):
    print("%-30s %6d %8d %8d %8d %12.3e   (%.6f; %.6f)" % (name, r[3], r[4], r[5], r[4] + r[5], r[2], r[0], r[1]))


# ОСНОВНАЯ ПРОГРАММА
eps = 0.01

print("=" * 110)
print("Метод Флетчера-Ривса с перезапуском (n = 2) | Вариант 4 | Старт: (-4; -4) | eps = %g" % eps)
print("=" * 110)
print("  k          x1          x2      F(x_k)         g1         g2    ||g||_2         d1         d2        h_k  beta_k+1     F(x_k+1)")
print("-" * 130)
r = fletcherReeves(computeF, computeGrad, -4.0, -4.0, eps, 0.01, True, 100, True)
print("-" * 130)
dist = math.sqrt((r[0] - 2.5)**2 + (r[1] - 1.0)**2)
print("x* = (%.6f; %.6f), F(x*) = %.6f" % (r[0], r[1], r[2]))
print("||x* - x_точн||_2 = %.2e  (x_точн = (2.5; 1), F = -10.5)" % dist)
print("Итог: n = %d, N_F = %d, N_grad = %d, всего = %d\n" % (r[3], r[4], r[5], r[4] + r[5]))

print("Функция Розенброка, старт (-1.2; 1):")
for restart in [True, False]:
    q = fletcherReeves(rosenbrockF, rosenbrockGrad, -1.2, 1.0, eps, 0.01, restart, 5000, False)
    print("  перезапуск %s: n = %d, N_F = %d, N_grad = %d, всего = %d, x* = (%.6f; %.6f), F(x*) = %.2e"
          % ("вкл " if restart else "выкл", q[3], q[4], q[5], q[4] + q[5], q[0], q[1], q[2]))
print()

# сравнение трёх методов на двух функциях
problems = [
    ("Вариант 4", computeF, computeGrad, -4.0, -4.0, 1000, 100),
    ("Функция Розенброка", rosenbrockF, rosenbrockGrad, -1.2, 1.0, 200000, 5000),
]
results = []
for name, F, grad, s1, s2, maxSD, maxFR in problems:
    print("=" * 110)
    print("%s | старт (%g; %g) | eps = %g" % (name, s1, s2, eps))
    print("=" * 110)
    print("%-30s %6s %8s %8s %8s %12s   x*" % ("Метод", "n", "N_F", "N_grad", "всего", "F(x*)"))
    print("-" * 100)
    rSD = steepestDescent(F, grad, s1, s2, eps, 0.01, maxSD)
    rNo = fletcherReeves(F, grad, s1, s2, eps, 0.01, False, maxFR, False)
    rRe = fletcherReeves(F, grad, s1, s2, eps, 0.01, True, maxFR, False)
    printRow("Антиградиент (точный поиск)", rSD)
    printRow("Флетчер-Ривс без перезапуска", rNo)
    printRow("Флетчер-Ривс с перезапуском", rRe)
    print()
    results.append((rSD, rNo, rRe))


# ГРАФИК
def draw(ax, k, title, xlim, ylim, levels, exact):
    X1, X2 = np.meshgrid(np.linspace(xlim[0], xlim[1], 500), np.linspace(ylim[0], ylim[1], 500))
    if k == 0:
        Z = 2*X1**2 + 3*X2**2 - 2*X1*X2 - 8*X1 - X2
    else:
        Z = (1 - X1)**2 + 100*(X2 - X1**2)**2
    ax.contour(X1, X2, Z, levels=levels, cmap="Blues_r", linewidths=0.8)
    rSD, rNo, rRe = results[k]
    sd = np.array(rSD[6])
    no = np.array(rNo[6])
    re = np.array(rRe[6])
    ax.plot(sd[:, 0], sd[:, 1], "-", color="red", lw=1.0, marker="o", ms=2, label="антиградиент (%d ит.)" % rSD[3])
    ax.plot(no[:, 0], no[:, 1], "--", color="green", lw=1.6, marker="s", ms=4, label="Ф-Р без перезапуска (%d ит.)" % rNo[3])
    ax.plot(re[:, 0], re[:, 1], "-", color="blue", lw=1.6, marker="^", ms=4, label="Ф-Р с перезапуском (%d ит.)" % rRe[3])
    ax.plot(sd[0, 0], sd[0, 1], "ks", ms=7, label="старт")
    ax.plot(exact[0], exact[1], "k*", ms=12, label="точный минимум")
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    ax.set_xlabel("x1")
    ax.set_ylabel("x2")
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="best")

fig, axs = plt.subplots(1, 2, figsize=(15, 6.5))
draw(axs[0], 0, "Вариант 4: старт (-4; -4)", (-5, 5), (-5, 4), [-10, -8, -4, 0, 10, 30, 60, 100], (2.5, 1.0))
draw(axs[1], 1, "Функция Розенброка: старт (-1.2; 1)", (-1.5, 1.5), (-0.5, 1.5),
     [0.05, 0.3, 1, 3, 10, 30, 100, 300], (1.0, 1.0))
fig.tight_layout()
fig.savefig("lr9_comparison.png", dpi=140)
print("График сохранён: lr9_comparison.png")
plt.show()
