#include <iostream>
#include <cmath>
#include <iomanip>
#include <vector>
#include <string>
#include <clocale>

using namespace std;

int g_calls = 0;

double f(double x) {
    g_calls++;
    return -(4.0 * x + 4.0) * exp(-x) + cos(x) + x;
}

void goldenSection(double a, double b, double eps, bool verbose,
    double& x_star, double& L_final, int& iters, int& nf) {
    g_calls = 0;
    const double tau = (sqrt(5.0) - 1.0) / 2.0;

    double x1 = a + (1.0 - tau) * (b - a);
    double x2 = a + tau * (b - a);
    double f1 = f(x1);
    double f2 = f(x2);
    int k = 0;

    while ((b - a) > eps) {
        if (f1 <= f2) {
            b = x2;
            x2 = x1;
            f2 = f1;
            x1 = a + (1.0 - tau) * (b - a);
            f1 = f(x1);
        }
        else {
            a = x1;
            x1 = x2;
            f1 = f2;
            x2 = a + tau * (b - a);
            f2 = f(x2);
        }
        k++;
    }
    x_star = (a + b) / 2.0;
    L_final = b - a;
    iters = k;
    nf = g_calls;
    if (verbose) {
        cout << "Золотое сечение: итераций " << k << ", N_f = " << nf << "\n";
    }
}

int main() {
    setlocale(LC_ALL, "Russian");
    double a0 = -1.25;
    double b0 = 0.75;
    double eps = 0.05;
    double delta = eps / 10.0;

    double L0 = b0 - a0;
    double R = L0 / eps;

    // числа Фибоначчи
    vector<long long> F = { 0, 1, 1 };
    while (F.back() < R) {
        F.push_back(F.back() + F[F.size() - 2]);
    }
    int N = (int)F.size() - 1;

    cout << "Расчет N:\n";
    cout << "L0 = " << L0 << ", eps = " << eps << ", R = L0/eps = " << R << "\n";
    cout << "Выбрано N = " << N << " (F[" << N << "] = " << F[N] << " >= " << R << ")\n";
    cout << "Всего шагов сужения интервала: " << N - 2 << "\n";
    cout << "Запланировано вычислений функции: N - 1 = " << N - 1 << "\n\n";

    double a = a0, b = b0;
    g_calls = 0;

    double x1 = a + ((double)F[N - 2] / F[N]) * (b - a);
    double x2 = a + ((double)F[N - 1] / F[N]) * (b - a);
    double f1 = f(x1);
    double f2 = f(x2);

    cout << fixed << setprecision(5);
    cout << "(в таблице - состояние уровня m ДО сужения интервала)\n";
    cout << "k   | m  | F[m-2]/F[m] | F[m-1]/F[m] | a_k      | b_k      | x1       | x2       | f(x1)    | f(x2)    | L_k      | Решение            | новых f\n";
    cout << string(140, '-') << "\n";

    // Цикл по уровням
    for (int m = N; m >= 3; m--) {
        int k = N - m;
        double pa = a, pb = b, px1 = x1, px2 = x2, pf1 = f1, pf2 = f2;
        double L_k = b - a;
        int before = g_calls;
        bool goLeft = (f1 <= f2);
        string decision = goLeft ? "f1 <= f2 -> b=x2" : "f1 > f2 -> a=x1";

        // Сужение интервала
        if (goLeft) {
            b = x2;
            x2 = x1;
            f2 = f1;
        }
        else {
            a = x1;
            x1 = x2;
            f1 = f2;
        }

        if (m > 3) {
            if (m - 1 == 3) {
                if (goLeft) {
                    x1 = x2;
                    f1 = f2;
                }
                x2 = x1 + delta;
                f2 = f(x2);
            }
            else if (goLeft) {
                x1 = a + ((double)F[m - 3] / F[m - 1]) * (b - a);
                f1 = f(x1);
            }
            else {
                x2 = a + ((double)F[m - 2] / F[m - 1]) * (b - a);
                f2 = f(x2);
            }
        }

        cout << setw(3) << k << " | "
            << setw(2) << m << " | "
            << setw(11) << (double)F[m - 2] / F[m] << " | "
            << setw(11) << (double)F[m - 1] / F[m] << " | "
            << setw(8) << pa << " | "
            << setw(8) << pb << " | "
            << setw(8) << px1 << " | "
            << setw(8) << px2 << " | "
            << setw(8) << pf1 << " | "
            << setw(8) << pf2 << " | "
            << setw(8) << L_k << " | "
            << left << setw(18) << decision << right << " | "
            << (g_calls - before) << "\n";
    }

    double x_star = (a + b) / 2.0;
    int nf_fib = g_calls;
    double f_star = f(x_star);
    double L_fin = b - a;

    cout << string(140, '=') << "\n";
    cout << "Результат метода Фибоначчи:\n";
    cout << "x* = " << x_star << "\n";
    cout << "f(x*) = " << f_star << "\n";
    cout << "Фактическая конечная длина L_кин = " << L_fin << "\n";
    cout << "Теоретическая гарантия L0 / F[N] = " << L0 / F[N] << "  (плюс delta = " << delta << " у последнего шага)\n";
    cout << "Количество вычислений функции N_f: " << nf_fib << "  (запланировано N - 1 = " << N - 1 << ")";
    if (nf_fib == N - 1) {
        cout << "  - совпадает\n";
    }
    else {
        cout << "  - НЕ СОВПАДАЕТ\n";
    }

    // Сравнение с ЛБ 3
    double xg, Lg;
    int itg, nfg;
    goldenSection(a0, b0, eps, false, xg, Lg, itg, nfg);

    cout << "\nСравнение с методом золотого сечения (ЛБ 3), интервал [" << a0 << ", " << b0
        << "], eps = " << eps << "\n";
    cout << left << setw(22) << "Метод" << setw(10) << "N_f" << setw(14) << "L_конечн." << setw(12) << "x*" << "\n";
    cout << string(58, '-') << "\n";
    cout << left << setw(22) << "Фибоначчи" << setw(10) << nf_fib << setw(14) << L_fin << setw(12) << x_star << "\n";
    cout << left << setw(22) << "Золотое сечение" << setw(10) << nfg << setw(14) << Lg << setw(12) << xg << "\n";
    cout << "Золотое сечение: " << itg << " итераций; Фибоначчи: " << N - 2 << " шагов.\n";
    cout << "Метод Фибоначчи при том же eps использует меньше вычислений f"
        << " (" << nf_fib << " против " << nfg << ") за счёт точно подобранного N.\n";

    return 0;
}
