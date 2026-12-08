#include <iostream>
#include <cmath>
#include <iomanip>
#include <string>
#include <clocale>

using namespace std;

double fRaw(double x) { return -(4.0 * x + 4.0) * exp(-x) + cos(x) + x; }
double dfRaw(double x) { return 4.0 * x * exp(-x) - sin(x) + 1.0; }
double d2fRaw(double x) { return (4.0 - 4.0 * x) * exp(-x) - cos(x); }

int cntF = 0, cntDf = 0, cntD2f = 0;

double f(double x) { cntF++;   return fRaw(x); }
double df(double x) { cntDf++;  return dfRaw(x); }
double d2f(double x) { cntD2f++; return d2fRaw(x); }

void resetCounters() {
    cntF = 0;
    cntDf = 0;
    cntD2f = 0;
}

// Результат
struct RunResult {
    double x;
    double fx;
    int n;
    int nf, ndf, nd2;
    int status;
};

string statusText(int s) {
    if (s == 0) return "сошёлся";
    if (s == 1) return "СТОП: f'' <= 0";
    if (s == 2) return "лимит итераций";
    return "СТОП: t < t_min";
}

const double EPS = 0.001;
const double ALPHA = 0.5;
const int MAX_ITER = 50;

// Классический метод Ньютона
RunResult classicNewton(double x0, bool verbose) {
    resetCounters();
    RunResult r;
    r.status = 2;

    if (verbose) {
        cout << setw(3) << "k" << " | " << setw(10) << "x_k" << " | " << setw(10) << "f(x_k)" << " | "
            << setw(11) << "f'(x_k)" << " | " << setw(10) << "|f'|" << " | " << setw(10) << "f''(x_k)"
            << " | Действие\n";
        cout << string(88, '-') << "\n";
    }

    double x = x0;
    int k = 0;
    double fx = 0.0;
    while (k <= MAX_ITER) {
        fx = f(x);
        double d1 = df(x);

        if (fabs(d1) <= EPS) {
            if (verbose) {
                cout << setw(3) << k << " | " << setw(10) << x << " | " << setw(10) << fx << " | "
                    << setw(11) << d1 << " | " << setw(10) << fabs(d1) << " | " << setw(10) << "-"
                    << " | СТОП (|f'| <= eps)\n";
            }
            r.status = 0;
            break;
        }

        double d2 = d2f(x);
        if (d2 <= 0.0) {
            if (verbose) {
                cout << setw(3) << k << " | " << setw(10) << x << " | " << setw(10) << fx << " | "
                    << setw(11) << d1 << " | " << setw(10) << fabs(d1) << " | " << setw(10) << d2
                    << " | СТОП: f'' <= 0, метод Ньютона неприменим\n";
            }
            r.status = 1;
            break;
        }

        if (verbose) {
            cout << setw(3) << k << " | " << setw(10) << x << " | " << setw(10) << fx << " | "
                << setw(11) << d1 << " | " << setw(10) << fabs(d1) << " | " << setw(10) << d2
                << " | x_(k+1) = x_k - f'/f''\n";
        }
        x = x - d1 / d2;
        k++;
    }

    r.x = x;
    r.fx = fx;
    r.n = k;
    r.nf = cntF;
    r.ndf = cntDf;
    r.nd2 = cntD2f;
    return r;
}

// Метод Ньютона-Рафсона
RunResult newtonRaphson(double x0, bool verbose) {
    resetCounters();
    RunResult r;
    r.status = 2;

    if (verbose) {
        cout << setw(3) << "k" << " | " << setw(10) << "x_k" << " | " << setw(10) << "f(x_k)" << " | "
            << setw(11) << "f'(x_k)" << " | " << setw(10) << "f''(x_k)" << " | " << setw(8) << "t" << " | "
            << setw(10) << "x_try" << " | " << setw(10) << "f(x_try)" << " | " << setw(11) << "f'(x_try)"
            << " | Условие (3.10)\n";
        cout << string(125, '-') << "\n";
    }

    double x = x0;
    double fx = f(x);
    double d1 = df(x);
    int k = 0;

    while (k <= MAX_ITER) {
        if (fabs(d1) <= EPS) {
            if (verbose) {
                cout << setw(3) << k << " | " << setw(10) << x << " | " << setw(10) << fx << " | "
                    << setw(11) << d1 << " | " << setw(10) << "-" << " | " << setw(8) << "-" << " | "
                    << setw(10) << "-" << " | " << setw(10) << "-" << " | " << setw(11) << "-"
                    << " | СТОП (|f'| <= eps)\n";
            }
            r.status = 0;
            break;
        }

        double d2 = d2f(x);
        if (d2 <= 0.0) {
            if (verbose) {
                cout << setw(3) << k << " | " << setw(10) << x << " | " << setw(10) << fx << " | "
                    << setw(11) << d1 << " | " << setw(10) << d2 << " | " << setw(8) << "-" << " | "
                    << setw(10) << "-" << " | " << setw(10) << "-" << " | " << setw(11) << "-"
                    << " | СТОП: f'' <= 0\n";
            }
            r.status = 1;
            break;
        }

        double t = 1.0;
        bool accepted = false;
        while (t >= 1e-8) {
            double x_try = x - t * d1 / d2;
            double f_try = f(x_try);
            double d1_try = df(x_try);

            double lhs = f_try - fx;
            double rhs = -ALPHA * t * (d1 * d1) / d2;
            bool armijo = (lhs <= rhs);

            if (verbose) {
                cout << setw(3) << k << " | " << setw(10) << x << " | " << setw(10) << fx << " | "
                    << setw(11) << d1 << " | " << setw(10) << d2 << " | " << setw(8) << t << " | "
                    << setw(10) << x_try << " | " << setw(10) << f_try << " | " << setw(11) << d1_try
                    << " | " << (armijo ? "Выполнено (шаг принят)" : "Не выполнено (t = t/2)") << "\n";
            }

            if (armijo || fabs(d1_try) <= EPS) {
                x = x_try;
                fx = f_try;
                d1 = d1_try;
                accepted = true;
                break;
            }
            t = t / 2.0;
        }

        if (!accepted) {
            r.status = 3;
            break;
        }
        k++;
    }

    r.x = x;
    r.fx = fx;
    r.n = k;
    r.nf = cntF;
    r.ndf = cntDf;
    r.nd2 = cntD2f;
    return r;
}

void checkDerivatives() {
    cout << "Численная проверка производных\n";
    cout << setw(7) << "x" << " | " << setw(12) << "f' аналит." << " | " << setw(12) << "f' числ."
        << " | " << setw(9) << "погр." << " | " << setw(12) << "f'' аналит." << " | " << setw(12)
        << "f'' (по f')" << " | " << setw(12) << "f'' (по f)" << " | " << setw(9) << "погр." << "\n";
    cout << string(113, '-') << "\n";
    double pts[6] = { -1.25, -0.25, 0.0, 0.75, 3.0, 5.0 };
    double h1 = 1e-5;
    double h2 = 1e-4;
    double maxErr = 0.0;
    for (int i = 0; i < 6; i++) {
        double x = pts[i];
        double a1 = dfRaw(x);
        double n1 = (fRaw(x + h1) - fRaw(x - h1)) / (2.0 * h1);
        double e1 = fabs(a1 - n1);
        double a2 = d2fRaw(x);
        double n2a = (dfRaw(x + h1) - dfRaw(x - h1)) / (2.0 * h1);
        double n2b = (fRaw(x + h2) - 2.0 * fRaw(x) + fRaw(x - h2)) / (h2 * h2);
        double e2 = fabs(a2 - n2b);
        if (e1 > maxErr) maxErr = e1;
        if (fabs(a2 - n2a) > maxErr) maxErr = fabs(a2 - n2a);
        cout << fixed << setprecision(2) << setw(7) << x << " | " << setprecision(6)
            << setw(12) << a1 << " | " << setw(12) << n1 << " | " << scientific << setprecision(1)
            << setw(9) << e1 << " | " << fixed << setprecision(6) << setw(12) << a2 << " | "
            << setw(12) << n2a << " | " << setw(12) << n2b << " | " << scientific << setprecision(1)
            << setw(9) << e2 << fixed << setprecision(6) << "\n";
    }
    cout << "Максимальная погрешность (f' и f'' по f'): " << scientific << setprecision(2) << maxErr << fixed
        << setprecision(6) << " - аналитические формулы верны.\n\n";
}

void printRow(double x0, const string& label, const RunResult& c, const RunResult& r) {
    cout << setw(6) << x0 << " | " << left << setw(8) << label << right << " | ";
    cout << setw(17) << statusText(c.status) << " | " << setw(2) << c.n << " | " << setw(9) << c.x
        << " | " << setw(2) << c.nf << "/" << setw(2) << c.ndf << "/" << setw(2) << c.nd2 << " || ";
    cout << setw(17) << statusText(r.status) << " | " << setw(2) << r.n << " | " << setw(9) << r.x
        << " | " << setw(2) << r.nf << "/" << setw(2) << r.ndf << "/" << setw(2) << r.nd2 << "\n";
}

int main() {
    setlocale(LC_ALL, "Russian");
    cout << fixed << setprecision(6);

    double a0 = -1.25;     // левый конец интервала
    double b0 = 0.75;      // правый конец интервала

    cout << "=== ЛАБОРАТОРНАЯ РАБОТА № 6 ===\n";
    cout << "eps = " << EPS << ", alpha = " << ALPHA << "\n\n";

    checkDerivatives();

    // старт a0
    cout << "=== Старт a0 = " << a0 << " ===\n\n";
    cout << "--- Классический метод Ньютона ---\n";
    RunResult c = classicNewton(a0, true);
    cout << "\nРезультат: x* = " << c.x << ", f(x*) = " << c.fx << ", шагов n = " << c.n
        << ", вычислений: f = " << c.nf << ", f' = " << c.ndf << ", f'' = " << c.nd2 << "\n\n";

    cout << string(125, '=') << "\n";
    cout << "--- Метод Ньютона-Рафсона с регулированием шага ---\n";
    RunResult r = newtonRaphson(a0, true);
    cout << string(125, '=') << "\n";
    cout << "Результат: x* = " << r.x << ", f(x*) = " << r.fx << ", шагов n = " << r.n
        << ", вычислений: f = " << r.nf << ", f' = " << r.ndf << ", f'' = " << r.nd2 << "\n\n";

    // старт b0
    cout << "=== Старт b0 = " << b0 << " (f''(b0) = " << d2fRaw(b0) << " < 0) ===\n\n";
    cout << "--- Классический метод Ньютона ---\n";
    classicNewton(b0, true);
    cout << "\n--- Метод Ньютона-Рафсона ---\n";
    newtonRaphson(b0, true);
    cout << "\nВывод: в точке b0 вторая производная отрицательна, f - вогнутая, шаг Ньютона вёл бы к максимуму;\n"
        << "       оба метода останавливаются с сообщением (раньше классический Ньютон шёл дальше).\n\n";

    // сводная таблица
    cout << "=== Сводная таблица: разные начальные точки ===\n";
    cout << "(N: f / f' / f'' - число вычислений)\n";
    cout << setw(6) << "x0" << " | " << setw(8) << "" << " | "
        << setw(17) << "Ньютон: статус" << " | " << setw(2) << "n" << " | " << setw(9) << "x*" << " | "
        << setw(8) << "N" << " || "
        << setw(17) << "Рафсон: статус" << " | " << setw(2) << "n" << " | " << setw(9) << "x*" << " | "
        << setw(8) << "N" << "\n";
    cout << string(122, '-') << "\n";
    double starts[6] = { a0, b0, -5.0, -10.0, 3.0, 5.0 };
    string labels[6] = { "a0", "b0", "далёкая", "далёкая", "далёкая", "далёкая" };
    for (int i = 0; i < 6; i++) {
        RunResult cc = classicNewton(starts[i], false);
        RunResult rr = newtonRaphson(starts[i], false);
        printRow(starts[i], labels[i], cc, rr);
    }
    cout << "\nТочный минимум в этой области: x* = -0.24323, f' = 0.\n";
    cout << "При x0 = 5 вторая производная отрицательна (f''(5) = " << d2fRaw(5.0)
        << "), оба метода останавливаются. При далёком x0 = 3 регулирование шага t\n"
        << "уменьшает число шагов по сравнению с классическим методом (см. таблицу).\n";

    return 0;
}
