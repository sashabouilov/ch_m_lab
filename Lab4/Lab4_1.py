import math

SAFE = {
    'x': 0.0, 'y': 0.0, 'z': 0.0,
    'sin': math.sin, 'cos': math.cos, 'tan': math.tan,
    'exp': math.exp, 'log': math.log, 'sqrt': math.sqrt, 'abs': abs,
    'pi': math.pi, 'e': math.e,
}


def make_func(expr):
    code = compile(expr, '<expr>', 'eval')

    def f(x, y=0.0, z=0.0):
        SAFE['x'] = x
        SAFE['y'] = y
        SAFE['z'] = z
        return float(eval(code, {'__builtins__': {}}, SAFE))

    return f


def read_input(filename):
    params = {}
    with open(filename, 'r', encoding='utf-8') as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            if '=' in line:
                k, v = line.split('=', 1)
                params[k.strip()] = v.strip()

    f = make_func(params['f'])
    x0 = float(params['x0'])
    x1 = float(params['x1'])
    y0 = float(params['y0'])
    z0 = float(params['z0'])
    h = float(params['h'])
    exact_y = make_func(params['exact_y']) if 'exact_y' in params else None
    exact_z = make_func(params['exact_z']) if 'exact_z' in params else None
    return f, x0, x1, y0, z0, h, exact_y, exact_z


# Вспомогательные функции для системы
def F_system(f, x, y, z):
    """Правая часть системы: (y', z') = (z, f(x,y,z))."""
    return z, f(x, y, z)


# Метод Эйлера (явный, 1-й порядок)
def euler(f, x0, y0, z0, h, N):
    xs = [x0 + i * h for i in range(N + 1)]
    ys = [0.0] * (N + 1)
    zs = [0.0] * (N + 1)
    ys[0] = y0
    zs[0] = z0
    for n in range(N):
        xn, yn, zn = xs[n], ys[n], zs[n]
        dy, dz = F_system(f, xn, yn, zn)
        ys[n + 1] = yn + h * dy
        zs[n + 1] = zn + h * dz
    return xs, ys, zs


# Метод Рунге–Кутты 4-го порядка
def rk4(f, x0, y0, z0, h, N):
    xs = [x0 + i * h for i in range(N + 1)]
    ys = [0.0] * (N + 1)
    zs = [0.0] * (N + 1)
    ys[0] = y0
    zs[0] = z0
    for n in range(N):
        xn, yn, zn = xs[n], ys[n], zs[n]
        k1y = h * zn
        k1z = h * f(xn, yn, zn)
        k2y = h * (zn + k1z / 2)
        k2z = h * f(xn + h / 2, yn + k1y / 2, zn + k1z / 2)
        k3y = h * (zn + k2z / 2)
        k3z = h * f(xn + h / 2, yn + k2y / 2, zn + k2z / 2)
        k4y = h * (zn + k3z)
        k4z = h * f(xn + h, yn + k3y, zn + k3z)
        ys[n + 1] = yn + (k1y + 2 * k2y + 2 * k3y + k4y) / 6
        zs[n + 1] = zn + (k1z + 2 * k2z + 2 * k3z + k4z) / 6
    return xs, ys, zs


# Метод Адамса 4-го порядка (Башфорт)
def adams(f, x0, y0, z0, h, N):
    xs = [x0 + i * h for i in range(N + 1)]

    xs0, ys0, zs0 = rk4(f, x0, y0, z0, h, min(3, N))
    ys = [0.0] * (N + 1)
    zs = [0.0] * (N + 1)
    for i in range(min(4, N + 1)):
        ys[i] = ys0[i]
        zs[i] = zs0[i]

    if N < 4:
        return xs, ys, zs

    for n in range(3, N):
        Fy = [zs[n], zs[n-1], zs[n-2], zs[n-3]]
        Fz = [f(xs[n], ys[n], zs[n]),
              f(xs[n-1], ys[n-1], zs[n-1]),
              f(xs[n-2], ys[n-2], zs[n-2]),
              f(xs[n-3], ys[n-3], zs[n-3])]

        ys[n+1] = ys[n] + h/24 * (55*Fy[0] - 59*Fy[1] + 37*Fy[2] - 9*Fy[3])
        zs[n+1] = zs[n] + h/24 * (55*Fz[0] - 59*Fz[1] + 37*Fz[2] - 9*Fz[3])

    return xs, ys, zs


# Погрешности и Рунге–Ромберга
def max_error(ys, exact_y, xs):
    if exact_y is None:
        return None
    return max(abs(ys[i] - exact_y(xs[i])) for i in range(len(xs)))


def runge_romberg_error(Y_h, Y_h2, p):
    """
    Y_h — решение с шагом h,
    Y_h2 — решение с шагом h/2, прореженное до узлов h,
    p — порядок метода.
    Возвращает (уточнённое значение, оценка погрешности Y_h2).
    """
    corrected = []
    err = []
    denom = 2 ** p - 1
    for i in range(len(Y_h2)):
        c = Y_h2[i] + (Y_h2[i] - Y_h[i]) / denom
        corrected.append(c)
        err.append(abs(Y_h2[i] - Y_h[i]) / denom)
    return corrected, err


def subsample(Y_h2, step):
    """Выбираем из Y_h2 элементы с индексами 0, step, 2*step, ..."""
    return Y_h2[::step]


# Печать
def print_solution(xs, ys, zs, header):
    print(f"\n{header}")
    z_header = "z = y'"
    print(f"{'i':>3} | {'x':>10} | {'y':>16} | {z_header:>16}")
    print("-" * 55)
    for i in range(len(xs)):
        print(f"{i:>3} | {xs[i]:>10.6f} | {ys[i]:>16.10f} | {zs[i]:>16.10f}")


def main():
    filename = "lab41"
    f, x0, x1, y0, z0, h, exact_y, exact_z = read_input(filename)

    L = x1 - x0
    N_f = L / h
    N = int(round(N_f))
    if abs(N - N_f) > 1e-9:
        raise ValueError(f"h = {h} не делит [{x0}, {x1}] нацело")

    print("\nЛабораторная работа 4.1: ОДУ 2-го порядка\n")
    print(f"Отрезок: [{x0}, {x1}]")
    print(f"Начальные условия: y({x0}) = {y0}, y'({x0}) = {z0}")
    print(f"Шаг: h = {h}, N = {N}")

    methods = [
        ("Эйлер",  euler,  1),
        ("RK4",    rk4,    4),
        ("Адамс",  adams,  4),
    ]

    results = {}
    for name, fn, p in methods:
        xs, ys, zs = fn(f, x0, y0, z0, h, N)
        # Решение с шагом h/2
        xs2, ys2, zs2 = fn(f, x0, y0, z0, h/2, 2*N)
        ys2_sub = subsample(ys2, 2)
        zs2_sub = subsample(zs2, 2)

        # Рунге–Ромберга: уточнение и оценка ошибки на h/2
        _, err_y = runge_romberg_error(ys, ys2_sub, p)
        _, err_z = runge_romberg_error(zs, zs2_sub, p)

        # Погрешность относительно точного
        err_exact_y = max_error(ys2_sub, exact_y, xs) if exact_y else None
        err_exact_z = max_error(zs2_sub, exact_z, xs) if exact_z else None

        results[name] = {
            'p': p,
            'xs': xs, 'ys': ys, 'zs': zs,
            'ys2': ys2_sub, 'zs2': zs2_sub,
            'err_rr_y': max(err_y),
            'err_rr_z': max(err_z),
            'err_exact_y': err_exact_y,
            'err_exact_z': err_exact_z,
        }

    # Печать таблиц решений (по желанию — можно вывести только результаты)
    for name in results:
        print_solution(results[name]['xs'],
                       results[name]['ys'],
                       results[name]['zs'],
                       f"\n{name}: решение с шагом h")

    # Сводная таблица погрешностей
    print("\nСводная таблица погрешностей")
    print(f"{'Метод':<10} | {'p':>2} | {'max|err_y| RR':>16} | {'max|err_z| RR':>16} "
          f"| {'max|err_y| vs exact':>20} | {'max|err_z| vs exact':>20}")
    print("-" * 110)
    for name in results:
        r = results[name]
        ey = f"{r['err_exact_y']:.3e}" if r['err_exact_y'] is not None else "  —"
        ez = f"{r['err_exact_z']:.3e}" if r['err_exact_z'] is not None else "  —"
        print(f"{name:<10} | {r['p']:>2} | {r['err_rr_y']:>16.3e} | {r['err_rr_z']:>16.3e} "
              f"| {ey:>20} | {ez:>20}")

    # Проверка порядка сходимости
    if exact_y is not None:
        print("\nПроверка порядка сходимости (по y на всём интервале)\n")
        print("Для метода порядка p отношение e(h/2)/e(h) должно быть ≈ 2^(-p)")
        print(f"\n{'Метод':<10} | {'e(h)':>14} | {'e(h/2)':>14} | {'отношение':>12} | {'p факт.':>10}")
        print("-" * 75)
        for name, fn, p in methods:
            xs, ys, _ = fn(f, x0, y0, z0, h, N)
            xs2, ys2, _ = fn(f, x0, y0, z0, h/2, 2*N)
            e_h = max(abs(ys[i] - exact_y(xs[i])) for i in range(len(xs)))
            e_h2 = max(abs(ys2[i] - exact_y(xs2[i])) for i in range(len(xs2)))
            ratio = e_h / e_h2 if e_h2 > 1e-16 else float('inf')
            p_fact = math.log2(ratio) if ratio > 0 and ratio != float('inf') else float('nan')
            print(f"{name:<10} | {e_h:>14.3e} | {e_h2:>14.3e} | {ratio:>12.3f} | {p_fact:>10.3f}")


if __name__ == "__main__":
    main()
