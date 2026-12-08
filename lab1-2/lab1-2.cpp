#include <iostream>
#include <cmath>
#include <iomanip>
#include <algorithm>
#include <clocale>
#include <string>

using namespace std;

int g_calls = 0;

double f(double x) {
    g_calls++;
    return -(4.0 * x + 4.0) * exp(-x) + cos(x) + x;
}

struct MethodResult {
    string name;
    double x;      // найденная точка
    double fx;     // f в найденной точке
    double L;      // длина конечного интервала
    int iters;     // число итераций
    int nf;        // число вычислений f
};

const string LINE(130, '-');

void svennMethod(double x0, double delta0, double& a_out, double& b_out, int& nf, bool verbose) {
    g_calls = 0;

    if (verbose) {
        cout << "                   Результаты поиска методом Свенна (x0 = " << x0
            << ", Delta_0 = " << delta0 << ")\n";
        cout << left
            << setw(16) << "№ итер., k"
            << setw(12) << "Delta"
            << setw(12) << "x_k"
            << setw(14) << "f(x_k)"
            << setw(26) << "f(x_k) < f(x_{k-1})?"
            << setw(20) << "[a_0, b_0]" << endl;
        cout << LINE << "\n";
    }

    int k = 0;
    int p = 0;
    double delta = delta0;
    double x_k = x0;
    double f_k = f(x_k);
    double x_prev = x_k;

    if (verbose) {
        cout << left
            << setw(16) << k
            << setw(12) << fixed << setprecision(4) << delta
            << setw(12) << x_k
            << setw(14) << f_k
            << setw(26) << "-"
            << setw(20) << "-" << endl;
    }

    bool finished = false;
    while (!finished) {
        double x_next = x_k + delta;
        double f_next = f(x_next);

        if (f_next < f_k) {
            x_prev = x_k;
            x_k = x_next;
            f_k = f_next;
            k++;
            delta *= 2.0;

            if (verbose) {
                cout << left
                    << setw(16) << k
                    << setw(12) << fixed << setprecision(4) << delta
                    << setw(12) << x_k
                    << setw(14) << f_k
                    << setw(26) << "Да"
                    << setw(20) << "-" << endl;
            }
        }
        else {
            if (p == 0 && k == 0) {
                delta = -delta;
                p = 1;
            }
            else if (p == 1 && k == 0) {
                a_out = x0 - fabs(delta0);
                b_out = x0 + fabs(delta0);
                k++;
                if (verbose) {
                    cout << left
                        << setw(12) << k
                        << setw(12) << fixed << setprecision(4) << delta
                        << setw(12) << x_next
                        << setw(14) << f_next
                        << setw(26) << "Нет"
                        << "[" << a_out << ", " << b_out << "]" << endl;
                }
                finished = true;
            }
            else {
                a_out = min(x_prev, x_next);
                b_out = max(x_prev, x_next);
                k++;
                if (verbose) {
                    cout << left
                        << setw(12) << k
                        << setw(12) << fixed << setprecision(4) << delta
                        << setw(12) << x_next
                        << setw(14) << f_next
                        << setw(26) << "Нет"
                        << "[" << a_out << ", " << b_out << "]" << endl;
                }
                finished = true;
            }
        }
    }
    nf = g_calls;

    if (verbose) {
        cout << LINE << "\n";
        cout << "Результат (интервал Свенна): [" << a_out << ", " << b_out << "], L = "
            << (b_out - a_out) << ", N_f = " << nf << "\n\n\n";
    }
}

// Метод дихотомии
MethodResult dichotomyMethod(double a0, double b0, double sigma, double eps, bool verbose) {
    g_calls = 0;

    if (verbose) {
        cout << "                  Результаты поиска методом Дихотомии (sigma = " << sigma
            << ", eps = " << eps << ")\n";
        cout << left
            << setw(10) << "k"
            << setw(14) << "x1"
            << setw(14) << "x2"
            << setw(14) << "f(x1)"
            << setw(14) << "f(x2)"
            << setw(26) << "[a_k, b_k]"
            << setw(12) << "L_k" << endl;
        cout << LINE << "\n";
    }

    double ak = a0;
    double bk = b0;
    int k = 0;
    MethodResult r;
    r.name = "Дихотомия";

    while (true) {
        double Lk = bk - ak;

        if (Lk <= sigma) {
            double x_star = (ak + bk) / 2.0;
            double f_star = f(x_star);
            if (verbose) {
                cout << left << setw(10) << k << "L_k = " << fixed << setprecision(4) << Lk
                    << " <= sigma -> остановка, точки x1, x2 не вычисляются\n";
                cout << LINE << "\n";
                cout << "Результат: x* = " << x_star << ", f(x*) = " << f_star << "\n";
            }
            r.x = x_star;
            r.fx = f_star;
            r.L = Lk;
            r.iters = k;
            r.nf = g_calls;
            if (verbose) {
                cout << "Итераций: " << k << ", N_f = " << r.nf << " (2 на итерацию + 1 для f(x*))\n\n\n";
            }
            return r;
        }

        double mid = (ak + bk) / 2.0;
        double x1 = mid - eps / 2.0;
        double x2 = mid + eps / 2.0;
        double f1 = f(x1);
        double f2 = f(x2);

        if (verbose) {
            cout << left
                << setw(10) << k
                << setw(14) << fixed << setprecision(4) << x1
                << setw(14) << x2
                << setw(14) << f1
                << setw(14) << f2
                << "[" << setw(9) << ak << ", " << setw(9) << bk << "] "
                << setw(12) << Lk << endl;
        }

        if (f1 < f2) {
            bk = x2;
        }
        else {
            ak = x1;
        }
        k++;
    }
}

// Метод половинного деления
MethodResult intervalHalvingMethod(double a0, double b0, double sigma, bool verbose) {
    g_calls = 0;

    if (verbose) {
        cout << "            Результаты поиска методом Половинного Деления (sigma = " << sigma << ")\n";
        cout << left
            << setw(8) << "k"
            << setw(11) << "x1"
            << setw(11) << "x_m"
            << setw(11) << "x2"
            << setw(12) << "f(x1)"
            << setw(12) << "f(x_m)"
            << setw(12) << "f(x2)"
            << setw(26) << "[a_k, b_k]"
            << setw(10) << "L_k" << endl;
        cout << LINE << "\n";
    }

    double ak = a0;
    double bk = b0;
    int k = 0;

    double xm = (ak + bk) / 2.0;
    double fm = f(xm);

    MethodResult r;
    r.name = "Половинное деление  ";

    while (true) {
        double Lk = bk - ak;

        if (Lk <= sigma) {
            if (verbose) {
                cout << left << setw(8) << k << "L_k = " << fixed << setprecision(4) << Lk
                    << " <= sigma -> остановка, новые точки не вычисляются\n";
                cout << LINE << "\n";
                cout << "Результат: x* = " << xm << ", f(x*) = " << fm << " (значение уже известно)\n";
            }
            r.x = xm;
            r.fx = fm;
            r.L = Lk;
            r.iters = k;
            r.nf = g_calls;
            if (verbose) {
                cout << "Итераций: " << k << ", N_f = " << r.nf << " (1 на старте + 2 на итерацию)\n\n";
            }
            return r;
        }

        double x1 = ak + Lk / 4.0;
        double x2 = bk - Lk / 4.0;
        double f1 = f(x1);
        double f2 = f(x2);

        if (verbose) {
            cout << left
                << setw(8) << k
                << setw(11) << fixed << setprecision(4) << x1
                << setw(11) << xm
                << setw(11) << x2
                << setw(12) << f1
                << setw(12) << fm
                << setw(12) << f2
                << "[" << setw(9) << ak << ", " << setw(9) << bk << "] "
                << setw(10) << Lk << endl;
        }

        if (f1 < fm) {
            bk = xm;
            xm = x1;
            fm = f1;
        }
        else if (f2 < fm) {
            ak = xm;
            xm = x2;
            fm = f2;
        }
        else {
            ak = x1;
            bk = x2;
        }
        k++;
    }
}

void printComparison(const MethodResult res[], int count, double a0, double b0) {
    cout << "Сравнение методов по числу вычислений f (интервал [" << fixed << setprecision(4)
        << a0 << ", " << b0 << "], sigma = 0.05)\n";
    cout << left << setw(24) << "Метод  " << setw(10) << "итер.  " << setw(10) << "N_f"
        << setw(14) << "L_конечн.  " << setw(12) << "x*" << setw(12) << "f(x*)" << "\n";
    cout << string(82, '-') << "\n";
    for (int i = 0; i < count; i++) {
        cout << left << setw(24) << res[i].name << setw(10) << res[i].iters << setw(10) << res[i].nf
            << fixed << setprecision(4) << setw(14) << res[i].L << setw(12) << res[i].x
            << setw(12) << res[i].fx << "\n";
    }
    cout << "\n";
}

int main() {
    setlocale(LC_ALL, "Russian");

    double x0 = -0.25;
    double sigma = 0.05;
    double eps = 0.01;
    double delta_main = 0.25;

    // Свенн с основным шагом
    double a0 = 0.0, b0 = 0.0;
    int nfSvenn = 0;
    svennMethod(x0, delta_main, a0, b0, nfSvenn, true);

    // Эксперимент
    cout << "Влияние начального шага Delta_0 на метод Свенна\n";
    cout << left << setw(10) << "x0" << setw(10) << "Delta_0" << setw(22) << "[a, b]"
        << setw(10) << "L" << setw(8) << "N_f" << "\n";
    cout << string(60, '-') << "\n";
    double starts[2] = { -0.25, -1.25 };
    double deltas[4] = { 1.0, 0.5, 0.25, 0.1 };
    for (int s = 0; s < 2; s++) {
        for (int d = 0; d < 4; d++) {
            double a, b;
            int nf;
            svennMethod(starts[s], deltas[d], a, b, nf, false);
            cout << left << fixed << setprecision(2) << setw(10) << starts[s] << setw(10) << deltas[d]
                << "[" << setw(7) << a << ", " << setw(7) << b << "]  "
                    << setw(10) << (b - a) << setw(8) << nf << "\n";
        }
    }
    cout << "Вывод: при Delta_0 = 1 интервал [-1,25; 0,75] имеет L = 2 при том, что минимум почти в x0;\n"
        << "       Delta_0 = 0,25 даёт L = 0,5 за те же 3 вычисления f.\n\n\n";

    // Дихотомия и половинное деление на интервале Свенна
    MethodResult res[2];
    res[0] = dichotomyMethod(a0, b0, sigma, eps, true);
    res[1] = intervalHalvingMethod(a0, b0, sigma, true);

    cout << fixed << setprecision(4);
    printComparison(res, 2, a0, b0);

    // Сравнение при разных Delta_0
    cout << "Сравнение при разных Delta_0 (x0 = -0.25, sigma = 0.05, eps = 0.01)\n";
    cout << left << setw(10) << "Delta_0" << setw(12) << "Свенн N_f  " << setw(10) << "L_0"
        << setw(28) << "Дихотомия: итер / N_f  " << setw(28) << "Пол.деление: итер / N_f  " << "\n";
    cout << string(88, '-') << "\n";
    for (int d = 0; d < 4; d++) {
        double a, b;
        int nf;
        svennMethod(-0.25, deltas[d], a, b, nf, false);
        MethodResult rd = dichotomyMethod(a, b, sigma, eps, false);
        MethodResult rh = intervalHalvingMethod(a, b, sigma, false);
        cout << left << fixed << setprecision(2) << setw(10) << deltas[d] << setw(12) << nf
            << setw(10) << (b - a)
            << rd.iters << " / " << setw(24) << rd.nf
            << rh.iters << " / " << setw(24) << rh.nf << "\n";
    }

    return 0;
}
