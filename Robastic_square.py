import numpy as np
import matplotlib.pyplot as plt
from numpy.polynomial import polynomial as P


def robust_stability_square():
    """
    Функция для анализа робастной устойчивости по методу Найквиста.
    Строит диаграмму Найквиста и области устойчивости (квадраты).
    """

    # ----------------------------------------------------------------
    # Коэффициенты числителя и знаменателя
    # ----------------------------------------------------------------

    ncffs = np.array([1, 1, 3, 4, 1, 3])
    bcffs = np.array([1, 2, 2, 1, 2, 1])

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
    # Вычисление критических частот (границы устойчивости)
    # ----------------------------------------------------------------

    # Характеристические полиномы
    wp = np.polymul(u0cffs, vacffs) - np.polymul(v0cffs, uacffs)
    wm = np.polymul(u0cffs, vacffs) + np.polymul(v0cffs, uacffs)

    # Корни полиномов (критические частоты)
    roots_p = np.roots(wp)
    roots_m = np.roots(wm)
    rts_all = np.concatenate([roots_p, roots_m])

    # Отбираем только действительные положительные корни
    rts = rts_all[
        (rts_all.imag == 0) &  # действительные
        (rts_all.real > 0)      # положительные
    ].real

    print("=" * 60)
    print("Критические частоты (действительные положительные корни):")
    print("=" * 60)
    for i, rt in enumerate(rts):
        print(f"  ω_{i+1} = {rt:.6f}")

    # ----------------------------------------------------------------
    # Вычисление параметров неопределенности в критических точках
    # ----------------------------------------------------------------

    deltas = []
    for rt in rts:
        delta = np.polyval(u0cffs, rt) / np.polyval(uacffs, rt)
        deltas.append(delta)

    deltas = np.array(deltas)

    print("\nПараметры неопределенности (Δ):")
    print("-" * 60)
    for i, (omega, delta) in enumerate(zip(rts, deltas)):
        print(f"  ω = {omega:.6f},  Δ = {abs(delta):.6f}")

    # ----------------------------------------------------------------
    # Подготовка к построению графика
    # ----------------------------------------------------------------

    # Строки для легенды (значения |delta|)
    strs = [f"{abs(d):.4f}" for d in deltas]

    # Цветовая палитра (перевернутый 'jet')
    n_colors = min(5, len(deltas))
    colors = plt.cm.jet(np.linspace(0, 1, n_colors))
    colors = colors[::-1]  # flipud

    # ----------------------------------------------------------------
    # Построение графика
    # ----------------------------------------------------------------

    fig, ax = plt.subplots(figsize=(10, 8))

    # Диаграмма Найквиста
    ax.plot(xy_ticks[0, :], xy_ticks[1, :], 'b', linewidth=2.0,
            label='Диаграмма Найквиста')

    # Квадраты устойчивости для каждого Δ
    for k, (delta, color, label_str) in enumerate(zip(deltas, colors, strs)):
        # Вершины квадрата с полусторон ±delta
        vtx_x = [delta, -delta, -delta, delta, delta]
        vtx_y = [delta, delta, -delta, -delta, delta]

        ax.plot(vtx_x, vtx_y, color=color, linewidth=2.0,
                label=f'Δ = ±{label_str}')

    ax.grid(True, alpha=0.3)
    ax.axis('equal')
    ax.set_xlabel('Real', fontsize=12, fontweight='bold')
    ax.set_ylabel('Imaginary', fontsize=12, fontweight='bold')
    ax.set_title('Анализ робастной устойчивости (диаграмма Найквиста)',
                 fontsize=13, fontweight='bold')
    ax.legend(loc='best', fontsize=10)

    plt.tight_layout()
    plt.savefig('robust_stability_nyquist.png', dpi=150, bbox_inches='tight')
    plt.show()

    return xy_ticks, deltas, rts


# ====================================================================
# Точка входа
# ====================================================================
if __name__ == '__main__':
    robust_stability_square()