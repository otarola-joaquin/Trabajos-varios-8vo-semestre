"""Lab 2 Sistemas de Control (G7): metricas y figuras 3, 4 y 5 del informe.

Uso:  python lab2_figuras_y_metricas.py   (desde cualquier carpeta)
Requiere numpy, scipy, matplotlib y control. Lee los CSV de esta carpeta y
escribe fig3_tangente.svg, fig4_zn_sim.svg y fig5_mediciones.svg junto a ellos.
"""
import os, re
import numpy as np
import control as ct
from scipy.signal import medfilt, argrelmax
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

AQUI = os.path.dirname(os.path.abspath(__file__))
plt.rcParams.update({'font.size': 8, 'font.family': 'Arial', 'axes.linewidth': 0.6,
                     'lines.linewidth': 1.1, 'svg.fonttype': 'none'})

G = ct.tf([-0.02705, 0.06326], [1, 1.311, 1.035])   # V(s)/B(s)
DT = 0.1                                             # muestreo inferido del termino integral
Gd = ct.c2d(ct.ss(G), DT / 10)                       # planta discretizada fina para simular


def cargar(nombre):
    """Columnas: V requerida, V medida, error, error acumulado, accion B."""
    filas = []
    with open(os.path.join(AQUI, nombre), encoding='utf-8-sig') as f:
        for linea in f:
            n = re.findall(r'-?\d+\.?\d*', linea)
            if len(n) >= 5:
                filas.append([float(x) for x in n[:5]])
    return np.array(filas)


def simular(kp, ki, N, r=13, saturar=True, antiwindup=True):
    """Lazo discreto como el del microcontrolador: B = kp*e + ki*DT*sum(e),
    saturado a [0, 255]; con antiwindup el integrador se congela mientras satura."""
    x = np.zeros((2, 1)); acc = 0.0; v = 0.0; V = []; B = []
    for _ in range(N):
        e = r - v; acc += e; u = kp * e + ki * DT * acc
        if saturar and (u > 255 or u < 0):
            if antiwindup:
                acc -= e; u = kp * e + ki * DT * acc
            u = min(max(u, 0), 255)
        V.append(v); B.append(u)
        for _ in range(10):
            x = Gd.A @ x + Gd.B * u
        v = float((Gd.C @ x + Gd.D * u)[0, 0])
    return np.array(V), np.array(B)


def filtrar(v):
    vf = medfilt(v, 5)
    vf = np.convolve(vf, np.ones(5) / 5, mode='same')
    vf[:2] = vf[2]; vf[-2:] = vf[-3]
    return vf


def metricas(t, y, yf=None, y0=0.0, r=13):
    """td 50 %, tr 10-90 %, tp y Mp al maximo, ts banda 2 %."""
    yf = np.mean(y[-100:]) if yf is None else yf
    d = yf - y0
    td = t[np.argmax(y >= y0 + 0.5 * d)]
    tr = t[np.argmax(y >= y0 + 0.9 * d)] - t[np.argmax(y >= y0 + 0.1 * d)]
    ip = np.argmax(y)
    fuera = np.where(np.abs(y - yf) > 0.02 * yf)[0]
    ts = t[fuera[-1] + 1] if len(fuera) and fuera[-1] + 1 < len(t) else np.nan
    return dict(Vss=yf, ess=(r - yf) / r * 100, td=td, tr=tr, tp=t[ip],
                Mp=(y[ip] - yf) / d * 100, ts=ts)


def C(kp, ki=0, kd=0):
    return ct.tf([kd, kp, ki], [1, 0]) if (ki or kd) else ct.tf([kp], [1])


ZN_LA = {'P': (2.39,), 'PI': (2.15, 0.81), 'PID': (2.87, 1.79, 1.15)}
ZN_LC = {'P': (22.5,), 'PI': (20.25, 18.27), 'PID': (27, 40.6, 4.49)}
MEDICIONES = [('a) Medición 1: P, Act. 3', 'g7_p_med1.csv', 2.39, 0),
              ('b) Medición 2: PI, Act. 3', 'g7_pi_med2.csv', 2.15, 0.81),
              ('c) Medición 3: P, Act. 4', 'g7_p_med3.csv', 22.5, 0),
              ('d) Medición 4: PI, Act. 4', 'g7_pi_med4.csv', 20.25, 18.27)]


def parte1_tabla():
    print('Tabla 1 (escalon unitario):')
    for metodo, sets in (('Lazo abierto', ZN_LA), ('Lazo cerrado', ZN_LC)):
        for nombre, g in sets.items():
            T = ct.minreal(ct.feedback(C(*g) * G, 1), verbose=False)
            p = T.poles()
            if np.any(p.real >= 0):
                print(f'  {metodo} {nombre}: inestable, polos {np.round(p, 3)}'); continue
            t = np.linspace(0, 200, 200001); t, y = ct.step_response(T, t)
            m = metricas(t, y, yf=T.dcgain(), r=1)
            print(f'  {metodo} {nombre}: ' + ', '.join(f'{k}={v:.3g}' for k, v in m.items()))


def parte2_tabla():
    print('Tabla 2 (medido / simulado):')
    for nombre, f, kp, ki in MEDICIONES:
        d = cargar(f); v, e, ea, u = d[:, 1], d[:, 2], d[:, 3], d[:, 4]
        t = np.arange(len(v)) * DT
        ns = u < 255   # ajuste de ganancias cargadas sin muestras saturadas
        A = np.c_[e[ns], ea[ns]] if ki else e[ns, None]
        aj = np.linalg.lstsq(A, u[ns], rcond=None)[0]
        vs, us = simular(kp, ki, len(v))
        mm = metricas(t, filtrar(v)); ms = metricas(t, vs, yf=vs[-200:].mean())
        print(f'  {nombre}: ajuste {np.round(aj, 3)}' + (f' -> dt={aj[1] / ki:.4f}' if ki else ''))
        print('    medido  ', {k: round(float(x), 2) for k, x in mm.items()}, 'B_ss', u[-100:].mean().round(1))
        print('    simulado', {k: round(float(x), 2) for k, x in ms.items()}, 'B_ss', us[-200:].mean().round(1),
              'primer pico', round(float(vs[argrelmax(vs)[0][0]]), 2) if len(argrelmax(vs)[0]) else '-')


def figura3():
    t = np.linspace(0, 100, 10000); t, y = ct.step_response(G, t)
    m, b = 0.03188135, -0.0253592     # recta tangente del notebook lab2_sc.ipynb
    L, T = 0.80, 1.91
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.3, 2.1))
    a1.plot(t, y); a1.set_xlim(0, 30); a1.set_ylim(-0.01, 0.07)
    a1.set_xlabel('Tiempo [s]'); a1.set_ylabel('v(t) [m/s]'); a1.grid(ls=':', lw=0.5)
    a1.set_title('a) Respuesta al escalón unitario', fontsize=8, loc='left')
    tt = np.linspace(0, 3, 300)
    a2.plot(t, y); a2.plot(tt, m * tt + b, 'k--', lw=0.9); a2.axhline(y[-1], color='gray', ls=':', lw=0.8)
    a2.scatter([t[145]], [y[145]], s=14, color='white', edgecolor='k', zorder=3)
    a2.text(t[145] + 0.08, y[145] - 0.004, 'Cambio de concavidad', fontsize=7)
    a2.scatter([L, L + T], [0, y[-1]], s=12, color='k', zorder=3)
    a2.text(L + 0.05, -0.006, f'({L:.2f}, 0)', fontsize=7)
    a2.text(L + T - 0.75, y[-1] + 0.002, f'({L + T:.2f}, {y[-1]:.3f})', fontsize=7)
    a2.set_xlim(0, 3); a2.set_ylim(-0.01, 0.07); a2.set_xlabel('Tiempo [s]'); a2.grid(ls=':', lw=0.5)
    a2.set_title(f'b) Recta tangente: L = {L:.2f} s, τ = {T:.2f} s', fontsize=8, loc='left')
    fig.tight_layout(pad=0.3); fig.savefig(os.path.join(AQUI, 'fig3_tangente.svg'))


def figura4():
    colores = ['#1f77b4', '#d62728', '#2ca02c']
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.3, 2.3))
    for ax, sets, tf in ((a1, ZN_LA, 100), (a2, ZN_LC, 20)):
        t = np.linspace(0, tf, 20001)
        for (n, g), c in zip(sets.items(), colores):
            _, y = ct.step_response(ct.feedback(C(*g) * G, 1), t); ax.plot(t, y, color=c, label=n)
        ax.axhline(1, color='k', ls=':', lw=0.7); ax.grid(ls=':', lw=0.5); ax.set_xlim(0, tf)
        ax.set_xlabel('Tiempo [s]'); ax.legend(loc='lower right', fontsize=7, framealpha=1, edgecolor='none')
    a1.set_title('a) Z-N lazo abierto', fontsize=8, loc='left'); a1.set_ylabel('Salida y(t) [-]'); a1.set_ylim(-0.1, 1.2)
    a2.set_title('b) Z-N lazo cerrado', fontsize=8, loc='left'); a2.set_ylim(-1, 3)
    fig.tight_layout(pad=0.3); fig.savefig(os.path.join(AQUI, 'fig4_zn_sim.svg'))


def figura5():
    fig, axs = plt.subplots(2, 2, figsize=(6.3, 4.0))
    for ax, (n, f, kp, ki) in zip(axs.flat, MEDICIONES):
        d = cargar(f); v, u = d[:, 1], d[:, 4]; t = np.arange(len(v)) * DT
        vs, _ = simular(kp, ki, len(v))



        ax.plot(t, v, color='#b0b0b0', lw=0.6, label='Medida')
        ax.plot(t, filtrar(v), color='k', lw=0.9, label='Filtrada')
        ax.plot(t, vs, color='#1f77b4', ls='--', lw=1.0, label='Simulada')
        ax.axhline(13, color='#d62728', ls=':', lw=0.8, label='Referencia')
        ax.set_ylim(0, 16); ax.set_xlim(0, t[-1]); ax.grid(ls=':', lw=0.5); ax.set_title(n, fontsize=8, loc='left')
        ax2 = ax.twinx(); ax2.plot(t, u, color='#ff7f0e', lw=0.7, alpha=0.8, label='B medida')
        ax2.set_ylim(0, 300); ax2.tick_params(labelsize=7, colors='#c05f00')
        if ax in axs[:, 1]: ax2.set_ylabel('Acción B [-]', color='#c05f00')
        if ax in axs[:, 0]: ax.set_ylabel('Velocidad [m/s]')
        if ax in axs[1]: ax.set_xlabel('Tiempo [s]')
    h1, l1 = axs[0, 0].get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    fig.legend(h1 + h2, l1 + l2, loc='lower center', ncol=5, frameon=False, fontsize=7)
    fig.tight_layout(pad=0.3, rect=(0, 0.05, 1, 1)); fig.savefig(os.path.join(AQUI, 'fig5_mediciones.svg'))


if __name__ == '__main__':
    parte1_tabla(); parte2_tabla()
    figura3(); figura4(); figura5()
    print('Figuras guardadas en', AQUI)
