import numpy as np
import matplotlib.pyplot as plt


def robust_stability_disk():
    """
    Функция для анализа робастной устойчивости по методу Найквиста.
    Строит диаграмму Найквиста и области устойчивости (диски).
    """

    # ----------------------------------------------------------------
    # Коэффициенты числителя и знаменателя
    # ----------------------------------------------------------------

    ncffs = np.array([2, 2, 24, 14, 8, 2])
    bcffs = np.array([1, 1, 4, 2, 4, 1])

    polydim = len(ncffs)

    # ----------------------------------------------------------------
    # Формирование четных и нечетных полиномов (по степеням omega^2)
    # ----------------------------------------------------------------

    # Четные полиномы (коэффициенты при четных степенях)
    u0cffs = np.zeros(polydim)
    uacffs = np.zeros(polydim)
    for k in range(polydim - 1, -1, -2):
        idx = k
        u0cffs[idx] = ((-1) ** ((polydim - 1 - k) // 2)) * ncffs[k]
        uacffs[idx] = bcffs[k]

    # Нечетные полиномы (коэффициенты при нечетных степенях)
    v0cffs = np.zeros(polydim)
    vacffs = np.zeros(polydim)
    for k in range(polydim - 2, -1, -2):
        idx = k + 1
        v0cffs[idx] = ((-1) ** ((polydim - 2 - k) // 2)) * ncffs[k]
        vacffs[idx] = bcffs[k]

    # ----------------------------------------------------------------
    # Построение диаграммы Найквиста
    # ----------------------------------------------------------------

    count = 5001
    omega_ticks = np.linspace(0, 100, count)
    xy_ticks = np.zeros((2, count))

    for k in range(count):
        omega = omega_ticks[k]
        xy_ticks[0, k] = np.polyval(u0cffs, omega) / np.polyval(uacffs, omega)
        xy_ticks[1, k] = np.polyval(v0cffs, omega) / np.polyval(vacffs, omega)

    # ----------------------------------------------------------------
    # Вычисление критических частот и радиусов дисков устойчивости
    # ----------------------------------------------------------------

    # Производные числителя и знаменателя
    # polyder возвращает производную рациональной функции
    unum_der = np.polyder(u0cffs)
    uden_der = np.polyder(uacffs)
    vnum_der = np.polyder(v0cffs)
    vden_der = np.polyder(vacffs)

    # Вычисление производных x'(ω) и y'(ω) через правило Лейбница
    # d/dω [u/ua] = (u'*ua - u*ua') / ua^2
    # d/dω [v/va] = (v'*va - v*va') / va^2

    # Числитель результирующего полинома (приравниваем к нулю)
    # x'*y + x*y' = 0  =>  (u'*ua - u*ua')/ua^2 * v/va + u/ua * (v'*va - v*va')/va^2 = 0
    # Домножаем на ua^2 * va^2:
    # (u'*ua - u*ua') * v * va^2 + u * (v'*va - v*va') * ua^2 = 0

    term1_num = np.polymul(np.polymul(unum_der, uacffs), vacffs)
    term1_num = np.polymul(term1_num, vacffs)

    term2_num = np.polymul(np.polymul(vnum_der, vacffs), uacffs)
    term2_num = np.polymul(term2_num, uacffs)

    term1_num_sub = np.polymul(np.polymul(u0cffs, uden_der), vacffs)
    term1_num_sub = np.polymul(term1_num_sub, vacffs)

    term2_num_sub = np.polymul(np.polymul(v0cffs, vden_der), uacffs)
    term2_num_sub = np.polymul(term2_num_sub, uacffs)

    # Более прямой способ (как в MATLAB)
    res = (np.polymul(np.polymul(vnum_der, uden_der), np.polymul(v0cffs, uacffs)) +
           np.polymul(np.polymul(unum_der, vden_der), np.polymul(u0cffs, vacffs)))

    # Корни полинома (критические частоты)
    rts_all = np.roots(res)

    # Отбираем только действительные положительные корни
    rts = rts_all[
        (np.abs(rts_all.imag) < 1e-10) &  # действительные (с допуском на ошибки округления)
        (rts_all.real > 1e-10)             # положительные
    ].real

    print("=" * 60)
    print("Критические частоты (действительные положительные корни):")
    print("=" * 60)
    for i, rt in enumerate(rts):
        print(f"  ω_{i+1} = {rt:.6f}")

    # ----------------------------------------------------------------
    # Вычисление радиусов дисков в критических точках
    # ----------------------------------------------------------------

    deltas = []
    for rt in rts:
        x = np.polyval(u0cffs, rt) / np.polyval(uacffs, rt)
        y = np.polyval(v0cffs, rt) / np.polyval(vacffs, rt)
        radius = np.sqrt(x**2 + y**2)
        deltas.append(radius)

    deltas = np.array(deltas)

    print("\nРадиусы дисков устойчивости (в критических точках):")
    print("-" * 60)
    for i, (omega, delta) in enumerate(zip(rts, deltas)):
        print(f"  ω = {omega:.6f},  r = {delta:.6f}")

    # ----------------------------------------------------------------
    # Подготовка к построению графика
    # ----------------------------------------------------------------

    # Строки для легенды (значения радиусов)
    strs = [f"{abs(d):.4f}" for d in deltas]

    # Цветовая палитра (перевернутый 'jet')
    n_colors = min(5, len(deltas))
    colors = plt.cm.jet(np.linspace(0, 1, n_colors))
    colors = colors[::-1]  # flipud

    # Углы для окружностей
    phi = np.linspace(0, 2 * np.pi, 300)

    # ----------------------------------------------------------------
    # Построение графика
    # ----------------------------------------------------------------

    fig, ax = plt.subplots(figsize=(10, 8))

    # Диаграмма Найквиста
    ax.plot(xy_ticks[0, :], xy_ticks[1, :], 'b', linewidth=2.0,
            label='Диаграмма Найквиста')

    # Диски устойчивости для каждого радиуса
    for k, (delta, color, label_str) in enumerate(zip(deltas, colors, strs)):
        # Параметрическое уравнение окружности: x = r*cos(φ), y = r*sin(φ)
        circle_x = delta * np.cos(phi)
        circle_y = delta * np.sin(phi)

        ax.plot(circle_x, circle_y, color=color, linewidth=2.0,
                label=f'r = ±{label_str}')

    ax.grid(True, alpha=0.3)
    ax.axis('equal')
    ax.set_xlabel('Real', fontsize=12, fontweight='bold')
    ax.set_ylabel('Imaginary', fontsize=12, fontweight='bold')
    ax.set_title('Анализ робастной устойчивости (диаграмма Найквиста с дисками)',
                 fontsize=13, fontweight='bold')
    ax.legend(loc='best', fontsize=10)

    plt.tight_layout()
    plt.savefig('robust_stability_disks.png', dpi=150, bbox_inches='tight')
    plt.show()

    return xy_ticks, deltas, rts


# ====================================================================
# Точка входа
# ====================================================================
if __name__ == '__main__':
    robust_stability_disk()