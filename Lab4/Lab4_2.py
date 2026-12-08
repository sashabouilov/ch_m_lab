import math

SAFE = {
    'x': 0.0,
    'sin': math.sin, 'cos': math.cos, 'tan': math.tan,
    'exp': math.exp, 'log': math.log, 'sqrt': math.sqrt, 'abs': abs,
    'pi': math.pi, 'e': math.e,
}


def make_func(expr):
    code = compile(expr, '<expr>', 'eval')

    def f(x):
        SAFE['x'] = x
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

    def parse_num(key, default='0'):
        expr = params.get(key, default)
        if expr == '':
            return 0.0
        return float(eval(expr, {'__builtins__': {}}, SAFE))

    return {
        'a': make_func(params.get('a', '1')),
        'b': make_func(params.get('b', '0')),
        'c': make_func(params.get('c', '0')),
        'f': make_func(params.get('f', '0')),
        'x0': parse_num('x0'),
        'x1': parse_num('x1'),
        'A1': parse_num('A1'),
        'B1': parse_num('B1'),
        'C1': parse_num('C1'),
        'A2': parse_num('A2'),
        'B2': parse_num('B2'),
        'C2': parse_num('C2'),
        'h': parse_num('h'),
        'exact_y': make_func(params['exact_y']) if 'exact_y' in params else None,
        'exact_dy': make_func(params['exact_dy']) if 'exact_dy' in params else None,
    }


# Метод стрельбы
def rk4_ivp(rhs, x0, y0, z0, h, N):
    xs = [x0]
    ys = [y0]
    zs = [z0]
    x, y, z = x0, y0, z0
    for _ in range(N):
        k1y = h * z
        k1z = h * rhs(x, y, z)
        k2y = h * (z + k1z / 2)
        k2z = h * rhs(x + h / 2, y + k1y / 2, z + k1z / 2)
        k3y = h * (z + k2z / 2)
        k3z = h * rhs(x + h / 2, y + k2y / 2, z + k2z / 2)
        k4y = h * (z + k3z)
        k4z = h * rhs(x + h, y + k3y, z + k3z)
        y_new = y + (k1y + 2 * k2y + 2 * k3y + k4y) / 6
        z_new = z + (k1z + 2 * k2z + 2 * k3z + k4z) / 6
        y, z = y_new, z_new
        x += h
        xs.append(x)
        ys.append(y)
        zs.append(z)
    return xs, ys, zs


def shooting_method(data, h):
    a, b, c, f = data['a'], data['b'], data['c'], data['f']
    x0, x1 = data['x0'], data['x1']
    A1, B1, C1 = data['A1'], data['B1'], data['C1']
    A2, B2, C2 = data['A2'], data['B2'], data['C2']

    def rhs(x, y, z):
        ax = a(x)
        if abs(ax) < 1e-14:
            raise ZeroDivisionError(f"a(x)=0 at x={x}")
        return (f(x) - b(x) * z - c(x) * y) / ax

    def initial(eta):
        if abs(B1) > 1e-12:
            y0 = eta
            z0 = (C1 - A1 * eta) / B1
        else:
            y0 = C1 / A1
            z0 = eta
        return y0, z0

    def residual(eta):
        y0, z0 = initial(eta)
        N_steps = int(round((x1 - x0) / h))
        _, ys, zs = rk4_ivp(rhs, x0, y0, z0, h, N_steps)
        return A2 * ys[-1] + B2 * zs[-1] - C2

    eta0, eta1 = None, None
    if data['exact_y'] is not None and data['exact_dy'] is not None:
        if abs(B1) > 1e-12:
            eta0 = data['exact_y'](x0)
        else:
            eta0 = data['exact_dy'](x0)
        eta1 = eta0 + 0.5
    if eta0 is None or eta1 is None:
        eta0, eta1 = 0.0, 1.0

    f0 = residual(eta0)
    f1 = residual(eta1)

    eta = eta1
    for it in range(100):
        if abs(f1) < 1e-12:
            break
        if abs(f1 - f0) < 1e-15:
            print(f"[shooting] секущие стагнируют на it={it}")
            break
        eta2 = eta1 - f1 * (eta1 - eta0) / (f1 - f0)
        eta0, f0 = eta1, f1
        eta1 = eta2
        f1 = residual(eta1)
        eta = eta2

    y0, z0 = initial(eta)
    N_steps = int(round((x1 - x0) / h))
    xs, ys, zs = rk4_ivp(rhs, x0, y0, z0, h, N_steps)
    return xs, ys, zs, eta


# Конечно-разностный метод (прогонка)
def thomas(al, be, ga, de):
    M = len(be)
    cp = [0.0] * M
    dp = [0.0] * M
    cp[0] = ga[0] / be[0]
    dp[0] = de[0] / be[0]
    for k in range(1, M):
        denom = be[k] - al[k] * cp[k - 1]
        cp[k] = ga[k] / denom if k < M - 1 else 0.0
        dp[k] = (de[k] - al[k] * dp[k - 1]) / denom
    x = [0.0] * M
    x[-1] = dp[-1]
    for k in range(M - 2, -1, -1):
        x[k] = dp[k] - cp[k] * x[k + 1]
    return x


def finite_difference(data, h):
    a, b, c, f = data['a'], data['b'], data['c'], data['f']
    x0, x1 = data['x0'], data['x1']
    A1, B1, C1 = data['A1'], data['B1'], data['C1']
    A2, B2, C2 = data['A2'], data['B2'], data['C2']

    N = int(round((x1 - x0) / h))
    xs = [x0 + i * h for i in range(N + 1)]
    M = N - 1

    al = [0.0] * M
    be = [0.0] * M
    ga = [0.0] * M
    de = [0.0] * M

    for k in range(M):
        x = xs[k + 1]
        ai, bi, ci, di = a(x), b(x), c(x), f(x)
        al[k] = ai - bi * h / 2
        be[k] = -2 * ai + ci * h * h
        ga[k] = ai + bi * h / 2
        de[k] = di * h * h

    # Левое ГУ
    if abs(B1) < 1e-12:
        y0_fixed = C1 / A1
        de[0] -= al[0] * y0_fixed
        left_mode = 'dirichlet'
    else:
        D1 = h * A1 - B1
        k1 = -B1 / D1
        b1 = h * C1 / D1
        be[0] += al[0] * k1
        de[0] -= al[0] * b1
        left_mode = 'robin'

    # Правое ГУ
    if abs(B2) < 1e-12:
        yN_fixed = C2 / A2
        de[M - 1] -= ga[M - 1] * yN_fixed
        right_mode = 'dirichlet'
    else:
        D2 = h * A2 + B2
        kN = B2 / D2
        bN = h * C2 / D2
        be[M - 1] += ga[M - 1] * kN
        de[M - 1] -= ga[M - 1] * bN
        right_mode = 'robin'

    y_inner = thomas(al, be, ga, de)

    ys = [0.0] * (N + 1)
    for i in range(M):
        ys[i + 1] = y_inner[i]

    if left_mode == 'dirichlet':
        ys[0] = C1 / A1
    else:
        ys[0] = k1 * ys[1] + b1
    if right_mode == 'dirichlet':
        ys[N] = C2 / A2
    else:
        ys[N] = kN * ys[N - 1] + bN

    return xs, ys


# Оценка погрешности
def subsample(y, step):
    return y[::step]


def rr_error(Y_h, Y_h2, p):
    """Y_h2 — прореженное до сетки h."""
    denom = 2 ** p - 1
    err = max(abs(Y_h2[i] - Y_h[i]) for i in range(len(Y_h2))) / denom
    return err


def max_abs_diff(ys, xs, exact_y):
    return max(abs(ys[i] - exact_y(xs[i])) for i in range(len(xs)))


def main():
    filename = "lab42"
    data = read_input(filename)
    h = data['h']

    x0, x1 = data['x0'], data['x1']
    N = int(round((x1 - x0) / h))

    A1, B1, A2, B2 = data['A1'], data['B1'], data['A2'], data['B2']

    print("\nЛабораторная работа 4.2: краевая задача, ОДУ 2-го порядка\n")
    print(f"Отрезок: [{x0}, {x1}], h = {h}, N = {N}")
    print(f"BC1: {A1}·y(x0) + {B1}·y'(x0) = {data['C1']}")
    print(f"BC2: {A2}·y(x1) + {B2}·y'(x1) = {data['C2']}")
    print()

    # --- Метод стрельбы ---
    xs_s, ys_s, _, eta = shooting_method(data, h)
    xs_s2, ys_s2, _, _ = shooting_method(data, h / 2)
    ys_s2_sub = subsample(ys_s2, 2)

    err_s_rr = rr_error(ys_s, ys_s2_sub, 4)  # RK4 => p = 4
    err_s_exact = max_abs_diff(ys_s2, xs_s2, data['exact_y']) if data['exact_y'] else None

    # --- Конечно-разностный метод ---
    xs_fd, ys_fd = finite_difference(data, h)
    xs_fd2, ys_fd2 = finite_difference(data, h / 2)
    ys_fd2_sub = subsample(ys_fd2, 2)

    p_fd = 2 if (abs(B1) < 1e-12 and abs(B2) < 1e-12) else 1
    err_fd_rr = rr_error(ys_fd, ys_fd2_sub, p_fd)
    err_fd_exact = max_abs_diff(ys_fd2, xs_fd2, data['exact_y']) if data['exact_y'] else None

    # --- Печать таблицы ---
    exact = data['exact_y']
    print(f"{'x':>8} | {'y_shoot':>14} | {'y_FD':>14} "
          f"| {'y_exact':>14} | {'|err_sh|':>10} | {'|err_FD|':>10}")
    print("-" * 90)
    for i in range(N + 1):
        ys_ex = exact(xs_s[i]) if exact else float('nan')
        es = abs(ys_s[i] - ys_ex) if exact else float('nan')
        ef = abs(ys_fd[i] - ys_ex) if exact else float('nan')
        print(f"{xs_s[i]:>8.4f} | {ys_s[i]:>14.8f} | {ys_fd[i]:>14.8f} "
              f"| {ys_ex:>14.8f} | {es:>10.2e} | {ef:>10.2e}")

    print()
    print("Сводка погрешностей\n")
    print(f"Метод стрельбы:       η = y(x0)-параметр = {eta:.8f}")
    print(f"  RR-оценка (p=4):    {err_s_rr:.3e}")
    if err_s_exact is not None:
        print(f"  |err| vs exact:     {err_s_exact:.3e}")
    print()
    print(f"Конечно-разностный:   p = {p_fd}")
    print(f"  RR-оценка:          {err_fd_rr:.3e}")
    if err_fd_exact is not None:
        print(f"  |err| vs exact:     {err_fd_exact:.3e}")


if __name__ == "__main__":
    main()