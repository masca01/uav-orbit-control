"""MMAE 543 final project - orbit control of a fixed-wing UAV (PID, pole placement, LQI)

python project.py         prints the results and saves the figures in results/
python project.py video   also makes the animation of the orbit
"""
import os
import sys
import numpy as np
import sympy as sp
import control as ct
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle
from matplotlib import animation

out = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results')
os.makedirs(out, exist_ok=True)
np.set_printoptions(precision=4, suppress=True, linewidth=150)

# ---------------- parameters ----------------
m, S, rho, CD0, K, g = 2.5, 0.55, 1.225, 0.03, 0.05, 9.81
V0 = 18.0          # airspeed [m/s]
R = 150.0          # orbit radius [m]
H = 80.0           # orbit altitude [m]
N_LAPS = 3
W = 4.0            # crosswind blowing North [m/s]
OMEGA = V0 / R     # orbit frequency [rad/s]
T_LAP = 2 * np.pi / OMEGA
FIRE = np.array([2000.0, 150.0])

# ---------------- model and linearization ----------------
# states x = [V, gamma, h, d, e_chi], inputs u = [T, CL, phi], wind [w_n, w_t]
V, gam, h, d, e, T, CL, phi, wn, wt = sp.symbols('V gamma h d e_chi T C_L phi w_n w_t')
L = 0.5 * rho * V**2 * S * CL
D = 0.5 * rho * V**2 * S * (CD0 + K * CL**2)
f = sp.Matrix([(T - D) / m - g * sp.sin(gam),
               (L * sp.cos(phi) - m * g * sp.cos(gam)) / (m * V),
               V * sp.sin(gam),
               V * sp.cos(gam) * sp.sin(e) + wn,
               L * sp.sin(phi) / (m * V * sp.cos(gam)) - (V * sp.cos(gam) * sp.cos(e) + wt) / (R - d)])

# equilibrium: steady turn, L cos(phi0) = m g, L sin(phi0) = m V0^2/R, T0 = D0
phi0 = np.arctan(V0**2 / (g * R))
q0 = 0.5 * rho * V0**2 * S
CL0 = m * g / np.cos(phi0) / q0
T0 = q0 * (CD0 + K * CL0**2)
eq = {V: V0, gam: 0, h: H, d: 0, e: 0, T: T0, CL: CL0, phi: phi0, wn: 0, wt: 0}
print('phi0 =', np.rad2deg(phi0), 'deg   CL0 =', CL0, '  T0 =', T0, 'N')
print('f(eq) =', np.array(f.subs(eq), dtype=float).ravel())

A = np.array(f.jacobian([V, gam, h, d, e]).subs(eq), dtype=float)
B = np.array(f.jacobian([T, CL, phi]).subs(eq), dtype=float)
E = np.array(f.jacobian([wn, wt]).subs(eq), dtype=float)
M = B[[0, 1, 4], :]            # allocation matrix (like G), w = M u
Minv = np.linalg.inv(M)
C = np.zeros((3, 5)); C[0, 0] = C[1, 2] = C[2, 3] = 1     # y = [V, h, d]
print('A =\n', A, '\nB =\n', B, '\nM =\n', M, '\nM^-1 =\n', Minv)

# ---------------- analysis ----------------
print('open-loop eigenvalues:', np.linalg.eigvals(A))
print('rank ctrb =', np.linalg.matrix_rank(ct.ctrb(A, B)), '  rank obsv =', np.linalg.matrix_rank(ct.obsv(A, C)))

# integral states z' = r - y, xi = [x; z]
Aa = np.block([[A, np.zeros((5, 3))], [-C, np.zeros((3, 3))]])
Ba = np.vstack([B, np.zeros((3, 3))])
Ea = np.vstack([E, np.zeros((3, 2))])
print('rank ctrb augmented =', np.linalg.matrix_rank(ct.ctrb(Aa, Ba)))

# ---------------- PID and pole placement ----------------
# HW4 polynomials divided by 4: (s+0.5)(s+0.25) and (s+0.5)^2 (s+0.25)
cV = np.poly([-0.5, -0.25])
ch = np.poly([-0.5, -0.5, -0.25])
kPV, kIV = cV[1], cV[2]
kD, kP, kI = ch[1], ch[2], ch[3]          # same gains for altitude and cross-track
print('speed: kP =', kPV, ' kI =', kIV, '   alt/lat: kP =', kP, ' kI =', kI, ' kD =', kD)

# feedback in w = -Kw xi, xi = [dV, gamma, dh, d, e_chi, zV, zh, zd]
Kw_pid = np.zeros((3, 8))
Kw_pid[0, [0, 5]] = [kPV, -kIV]
Kw_pid[1, [1, 2, 6]] = [kD, kP / V0, -kI / V0]
Kw_pid[2, [4, 3, 7]] = [kD, kP / V0, -kI / V0]
# pole placement: same, plus the terms that cancel the coupling of A
Kw_pp = Kw_pid.copy()
Kw_pp[0, 0] += A[0, 0]
Kw_pp[0, 1] += A[0, 1]
Kw_pp[1, 0] += A[1, 0]
Kw_pp[2, 3] += A[4, 3]
K_pid = Minv @ Kw_pid
K_pp = Minv @ Kw_pp

# ---------------- LQI (Bryson's rule) ----------------
xmax = np.array([1.0, np.deg2rad(5), 2.0, 10.0, np.deg2rad(10), 2.0, 4.0, 20.0])
umax = np.array([3.0, 0.1, np.deg2rad(20)])
Q = np.diag(1 / xmax**2)
Ru = np.diag(1 / umax**2)
K_lqi, P, _ = ct.lqr(Aa, Ba, Q, Ru)
K_lqi = np.asarray(K_lqi)

ctrl = {'PID': K_pid, 'PP': K_pp, 'LQI': K_lqi}
labels = {'PID': 'PID', 'PP': 'Pole placement', 'LQI': 'LQI'}
eigs = {}
for name, Kc in ctrl.items():
    eigs[name] = np.sort_complex(np.linalg.eigvals(Aa - Ba @ Kc))
    print(f'\nK_{name} =\n', Kc, '\neigenvalues:', eigs[name])
target = np.sort_complex(np.array([-0.5, -0.25, -0.5, -0.5, -0.25, -0.5, -0.5, -0.25]))
print('\npole placement error:', np.abs(eigs['PP'] - target).max())

# ---------------- Lyapunov ----------------
# pole placement channels (HW4 Part 3)
A2 = np.array([[0, 1], [-kIV, -kPV]])
A3 = np.array([[0, 1, 0], [0, 0, 1], [-kI, -kP, -kD]])
P2 = ct.lyap(A2.T, np.eye(2))
P3 = ct.lyap(A3.T, np.eye(3))
lam = np.r_[np.linalg.eigvalsh(P2), np.linalg.eigvalsh(P3)]
print('P2 =\n', P2, '\nP3 =\n', P3)
print('kappa =', np.sqrt(lam.max() / lam.min()), '  beta =', 1 / (2 * lam.max()))
# LQI: the Riccati matrix P is a Lyapunov function
Acl = Aa - Ba @ K_lqi
print('LQI: min eig P =', np.linalg.eigvalsh(P).min(),
      '  residual =', np.abs(Acl.T @ P + P @ Acl + Q + K_lqi.T @ Ru @ K_lqi).max())

# ---------------- simulation: 3 laps, wind from lap 2 ----------------
t = np.linspace(0, N_LAPS * T_LAP, 6001)
theta = -np.pi / 2 + OMEGA * t
on = t >= T_LAP
wind_n = -W * np.sin(theta) * on
wind_t = W * np.cos(theta) * on
x0 = [-1.0, 0, 5.0, 10.0, 0, 0, 0, 0]       # 1 m/s slow, 5 m high, 10 m inside

sim = {}
for name, Kc in ctrl.items():
    res = ct.forced_response(ct.ss(Aa - Ba @ Kc, Ea, np.eye(8), 0), t, np.vstack([wind_n, wind_t]), X0=x0)
    sim[name] = (res.states, -Kc @ res.states)

lap1 = t < T_LAP
lap3 = t >= 2 * T_LAP
for name, Kc in ctrl.items():
    x, du = sim[name]
    G = ct.ss(Aa - Ba @ Kc, Ea, np.eye(8)[3:4], 0)        # wind -> d
    Gj = np.asarray(G(1j * OMEGA)).reshape(2)
    effort = np.sum((du / umax[:, None])**2, axis=0)
    print(f'\n{name}:')
    print('  settling d < 2 m: %.1f s   overshoot %.2f m' % (t[lap1][np.abs(x[3][lap1]) > 2][-1], -x[3][lap1].min()))
    print('  settling h < 1 m: %.1f s' % t[lap1][np.abs(x[2][lap1]) > 1][-1])
    print('  max |d| lap 3: %.2f m   predicted W|G_W(j w_o)|: %.2f m   RMS d wind: %.2f m'
          % (np.abs(x[3][lap3]).max(), W * abs(1j * Gj[0] + Gj[1]), np.sqrt(np.mean(x[3][on]**2))))
    print('  max |dh|, |dV| in wind: %.3f m, %.3f m/s' % (np.abs(x[2][on]).max(), np.abs(x[0][on]).max()))
    print('  T: %.1f to %.1f N   CL: %.2f to %.2f   phi: %.0f to %.0f deg   bank change in wind: %.1f deg'
          % ((T0 + du[0]).min(), (T0 + du[0]).max(), (CL0 + du[1]).min(), (CL0 + du[1]).max(),
             np.rad2deg(phi0 + du[2]).min(), np.rad2deg(phi0 + du[2]).max(), np.rad2deg(np.abs(du[2][on]).max())))
    print('  effort: total %.2f   first 20 s %.2f   in the wind %.2f'
          % (np.trapezoid(effort, t), np.trapezoid(effort[t <= 20], t[t <= 20]), np.trapezoid(effort[on], t[on])))

# ---------------- frequency domain ----------------
w = np.logspace(-3, 1.5, 1500)
freq = {}
for name, Kc in ctrl.items():
    Lj = np.asarray(ct.ss(Aa, Ba @ Minv, M @ Kc, 0)(1j * w))     # loop broken at the inputs w
    sig = np.array([np.linalg.svd(np.linalg.inv(np.eye(3) + Lj[:, :, i]), compute_uv=False)[0]
                    for i in range(len(w))])
    G = ct.ss(Aa - Ba @ Kc, Ea, np.eye(8)[3:4], 0)
    Gw = np.asarray(G(1j * w))
    Gw = np.abs(1j * Gw[0, 0] + Gw[0, 1])
    G0 = np.asarray(G(1j * OMEGA)).reshape(2)
    freq[name] = (sig, Gw)
    print(f'\n{name}: peak sigma(S) = %.2f   |G_W(j w_o)| = %.2f' % (sig.max(), abs(1j * G0[0] + G0[1])))
    # one loop open, the other two closed
    for k, loop in enumerate(['speed', 'altitude', 'lateral']):
        o = [j for j in range(3) if j != k]
        Lk = np.zeros(len(w), complex)
        for i in range(len(w)):
            Li = Lj[:, :, i]
            Lk[i] = Li[k, k] - Li[k, o] @ np.linalg.solve(np.eye(2) + Li[np.ix_(o, o)], Li[o, k])
        gm, pm = ct.stability_margins(ct.frd(Lk, w))[:2]
        print('  %-8s GM = %.3f   PM = %.0f deg' % (loop, gm, pm))

# ---------------- figures ----------------
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Times New Roman', 'Times', 'DejaVu Serif'],
                     'mathtext.fontset': 'stix', 'font.size': 8, 'axes.labelsize': 8, 'legend.fontsize': 7,
                     'xtick.labelsize': 7, 'ytick.labelsize': 7, 'lines.linewidth': 1.0,
                     'axes.grid': True, 'grid.alpha': 0.3, 'savefig.bbox': 'tight', 'savefig.pad_inches': 0.02})
COL = 3.45
circ = np.linspace(0, 2 * np.pi, 400)
colors = {'PID': '#7f7f7f', 'PP': '#1f77b4', 'LQI': '#cc0033'}
styles = {'PID': '-', 'PP': '--', 'LQI': '-'}


def save(fig, name):
    fig.savefig(os.path.join(out, name))
    plt.close(fig)


def orbit_xy(x):
    # ground track from the linear simulation
    th = np.zeros_like(t); th[0] = -np.pi / 2
    for i in range(len(t) - 1):
        th[i + 1] = th[i] + ((V0 + x[0, i]) * np.cos(x[4, i]) + wind_t[i]) / (R - x[3, i]) * (t[i + 1] - t[i])
    r = R - x[3]
    return FIRE[0] + r * np.cos(th), FIRE[1] + r * np.sin(th)


# mission
pts, tag = [], []
for s in np.arange(0, FIRE[0], 2.0):
    pts.append([s, 0.0]); tag.append(0)
for th in np.arange(-np.pi / 2, -np.pi / 2 + 2 * np.pi * (N_LAPS + 0.5), 2.0 / R):
    pts.append(FIRE + R * np.array([np.cos(th), np.sin(th)])); tag.append(1)
for s in np.arange(FIRE[0], 0, -2.0):
    pts.append([s, 2 * R]); tag.append(2)
for th in np.arange(np.pi / 2, 3 * np.pi / 2, 2.0 / R):
    pts.append(np.array([0.0, R]) + R * np.array([np.cos(th), np.sin(th)])); tag.append(2)
pts, tag = np.array(pts), np.array(tag)
fig, ax = plt.subplots(figsize=(COL, 1.45))
ax.plot(pts[tag != 1, 0], pts[tag != 1, 1], '.', ms=0.6, color='0.55')
ax.plot(pts[tag == 1, 0], pts[tag == 1, 1], '-', color=colors['LQI'], lw=1.4, label='studied: orbit')
ax.plot(0, 0, 'ks', ms=4); ax.text(40, -120, 'launch', fontsize=7)
ax.plot(*FIRE, marker='*', color='#ff6600', ms=9, mec='k', mew=0.4, ls='none')
ax.text(FIRE[0] - 330, FIRE[1] - 40, 'fire', fontsize=7)
ax.text(400, 40, 'outbound', fontsize=7, color='0.4'); ax.text(400, 330, 'return', fontsize=7, color='0.4')
ax.add_patch(FancyArrowPatch((1450, -110), (1450, 70), arrowstyle='-|>', mutation_scale=8, color='tab:blue'))
ax.text(1480, -90, 'wind 4 m/s', fontsize=7, color='tab:blue')
ax.set_aspect('equal'); ax.set_xlim(-200, 2250); ax.set_ylim(-160, 420)
ax.set_xlabel('East [m]'); ax.set_ylabel('North [m]')
ax.legend(loc='center', bbox_to_anchor=(1300, 150), bbox_transform=ax.transData, fontsize=6)
save(fig, 'mission.pdf')

# camera geometry
fig, ax = plt.subplots(figsize=(COL, 1.6))
dep = np.arctan(H / R)
ax.plot([-15, R + 30], [0, 0], color='0.5', lw=0.8)
ax.plot(0, 0, marker='*', color='#ff6600', ms=11, mec='k', mew=0.4)
ax.text(-12, -16, 'fire', fontsize=7)
ax.plot([R, 0], [H, 0], '-', color='#cc0033', lw=1.0)
for a in (dep - np.deg2rad(22.5), dep + np.deg2rad(22.5)):
    ax.plot([R, R - 120 * np.cos(a)], [H, H - 120 * np.sin(a)], ':', color='#cc0033', lw=0.8)
ax.plot([R - 20 * np.cos(phi0), R + 20 * np.cos(phi0)], [H - 20 * np.sin(phi0), H + 20 * np.sin(phi0)], 'k', lw=2.4)
ax.plot([R, R + 32], [H, H], 'k--', lw=0.5)
ax.text(R + 8, H + 9, rf'bank $\phi_0={np.rad2deg(phi0):.1f}^\circ$', fontsize=7)
ax.text(8, 8, rf'line of sight {np.rad2deg(dep):.1f}$^\circ$ down', fontsize=6.5, color='#cc0033',
        rotation=np.rad2deg(dep), rotation_mode='anchor')
ax.text(25, 88, r'field of view $\pm22.5^\circ$', fontsize=6.5, color='#cc0033')
ax.annotate('', xy=(0, -28), xytext=(R, -28), arrowprops=dict(arrowstyle='<->', lw=0.6))
ax.text(R / 2 - 20, -42, 'R = 150 m', fontsize=7)
ax.annotate('', xy=(R + 22, 0), xytext=(R + 22, H), arrowprops=dict(arrowstyle='<->', lw=0.6))
ax.text(R + 26, H / 2 - 4, '80 m', fontsize=7)
ax.set_aspect('equal'); ax.set_xlim(-25, R + 70); ax.set_ylim(-48, H + 22); ax.axis('off')
save(fig, 'camera.pdf')

# wind seen from the orbit
fig, ax = plt.subplots(figsize=(COL, 2.1))
ax.plot(np.cos(circ), np.sin(circ), 'k:', lw=0.8)
ax.plot(0, 0, marker='*', color='#ff6600', ms=10, mec='k', mew=0.4)
ax.text(-0.2, -0.22, 'fire', fontsize=7)
th = np.deg2rad(-60)
p = np.array([np.cos(th), np.sin(th)])
tv = np.array([-np.sin(th), np.cos(th)]); nv = -p
ax.plot([0, 0.38], [0, 0], color='0.5', lw=0.6)
ax.plot([0, p[0]], [0, p[1]], color='0.5', lw=0.6)
arc = np.linspace(0, th, 30)
ax.plot(0.3 * np.cos(arc), 0.3 * np.sin(arc), 'k', lw=0.6)
ax.text(0.33, -0.28, r'$\theta$', fontsize=8)
for v, lab, off in [(tv, r'$\hat t$ (path)', [0.04, 0.02]), (nv, r'$\hat n$ (to the fire)', [-0.62, 0.05])]:
    ax.plot([p[0], p[0] + 1.05 * v[0]], [p[1], p[1] + 1.05 * v[1]], color='0.6', lw=0.6, ls='--')
    ax.text(*(p + 1.05 * v + off), lab, fontsize=7, color='0.35')
Wv = np.array([0.0, 0.8])
wtv, wnv = Wv @ tv, Wv @ nv
for vec, col in [(Wv, 'tab:blue'), (wtv * tv, '#cc0033'), (wnv * nv, '#cc0033')]:
    ax.add_patch(FancyArrowPatch(p, p + vec, color=col, arrowstyle='-|>', mutation_scale=9, lw=1.2))
ax.plot([p[0] + wtv * tv[0], p[0] + Wv[0]], [p[1] + wtv * tv[1], p[1] + Wv[1]], ':', color='0.6', lw=0.6)
ax.plot([p[0] + wnv * nv[0], p[0] + Wv[0]], [p[1] + wnv * nv[1], p[1] + Wv[1]], ':', color='0.6', lw=0.6)
ax.text(*(p + Wv + [0.05, -0.07]), 'wind $W$', fontsize=7, color='tab:blue')
ax.text(*(p + wtv * tv + [0.05, -0.08]), r'$w_t=W\cos\theta$', fontsize=7, color='#cc0033')
ax.text(*(p + wnv * nv + [-0.1, -0.12]), r'$w_n=-W\sin\theta$', fontsize=7, color='#cc0033', ha='right')
ax.plot(*p, 'ko', ms=4)
ax.text(p[0] + 0.05, p[1] - 0.13, 'UAV', fontsize=7)
ax.set_aspect('equal'); ax.set_xlim(-1.1, 1.75); ax.set_ylim(-1.12, 0.75); ax.axis('off')
save(fig, 'wind.pdf')

# open loop: 10 m offset, and wind only
tt = np.linspace(0, N_LAPS * T_LAP, 3001)
th = -np.pi / 2 + OMEGA * tt
ol = ct.ss(A, E, np.eye(5)[3:4], 0)
r1 = ct.forced_response(ol, tt, np.zeros((2, len(tt))), X0=[0, 0, 0, 10.0, 0])
r2 = ct.forced_response(ol, tt, np.vstack([-W * np.sin(th), W * np.cos(th)]), X0=np.zeros(5))
fig, axs = plt.subplots(2, 1, figsize=(COL, 2.1), sharex=True)
axs[0].plot(tt, np.squeeze(r1.outputs), 'k')
axs[0].set_ylabel('$d$ [m]'); axs[0].set_title('10 m offset, no wind', fontsize=7)
axs[1].plot(tt, np.squeeze(r2.outputs), color='tab:blue')
axs[1].set_ylabel('$d$ [m]'); axs[1].set_title('no offset, 4 m/s crosswind', fontsize=7)
axs[1].set_xlabel('$t$ [s]')
for ax in axs:
    for k in (1, 2):
        ax.axvline(k * T_LAP, color='k', lw=0.4, ls=':')
fig.tight_layout(h_pad=0.4)
save(fig, 'openloop.pdf')

# closed-loop eigenvalues
fig, ax = plt.subplots(figsize=(COL, 1.7))
for name, mk in zip(ctrl, ['o', 's', '^']):
    ax.plot(eigs[name].real, eigs[name].imag, mk, mfc='none', color=colors[name], ms=4, label=labels[name])
ax.plot(target.real, target.imag, 'k+', ms=6, label='PID/PP targets')
ax.axvline(0, color='k', lw=0.5)
ax.set_xlabel('Re'); ax.set_ylabel('Im'); ax.set_xlim(-2.15, 0.1)
ax.legend(ncol=4, fontsize=6, loc='lower center', bbox_to_anchor=(0.5, 1.0), frameon=False,
          handletextpad=0.3, columnspacing=1.0)
save(fig, 'poles.pdf')

# tracking
fig, axs = plt.subplots(3, 1, figsize=(COL, 3.2), sharex=True)
for name in ctrl:
    x = sim[name][0]
    axs[0].plot(t, x[3], styles[name], color=colors[name], label=labels[name])
    axs[1].plot(t, x[2], styles[name], color=colors[name])
    axs[2].plot(t, x[0], styles[name], color=colors[name])
for ax in axs:
    ax.axvspan(T_LAP, t[-1], color='#dceaf7', alpha=0.5, lw=0)
    for k in (1, 2):
        ax.axvline(k * T_LAP, color='k', lw=0.4, ls=':')
axs[0].set_ylabel('$d$ [m]'); axs[1].set_ylabel(r'$\Delta h$ [m]'); axs[2].set_ylabel(r'$\Delta V$ [m/s]')
axs[2].set_xlabel('$t$ [s]')
axs[0].legend(ncol=3, loc='lower center', bbox_to_anchor=(0.5, 1.0), frameon=False)
axs[1].text(T_LAP + 3, 3.2, 'crosswind on (laps 2-3)', fontsize=7, color='tab:blue')
save(fig, 'tracking.pdf')

# ground track
fig, ax = plt.subplots(figsize=(COL, 2.4))
ax.plot(FIRE[0] + R * np.cos(circ), FIRE[1] + R * np.sin(circ), 'k:', lw=0.8, label='orbit')
for name in ctrl:
    ax.plot(*orbit_xy(sim[name][0]), styles[name], color=colors[name], label=labels[name], lw=0.9)
ax.plot(*FIRE, marker='*', color='#ff6600', ms=10, mec='k', mew=0.4, ls='none')
ax.add_patch(FancyArrowPatch((FIRE[0] + 205, FIRE[1] - 60), (FIRE[0] + 205, FIRE[1] + 60),
                             arrowstyle='-|>', mutation_scale=8, color='tab:blue'))
ax.text(FIRE[0] + 170, FIRE[1] - 95, 'wind', fontsize=7, color='tab:blue')
ax.set_aspect('equal'); ax.set_xlabel('East [m]'); ax.set_ylabel('North [m]')
ax.set_xlim(FIRE[0] - 200, FIRE[0] + 240); ax.set_ylim(FIRE[1] - 190, FIRE[1] + 175)
ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=4, fontsize=6, frameon=False,
          handlelength=1.6, columnspacing=1.0)
save(fig, 'orbit.pdf')

# inputs
fig, axs = plt.subplots(3, 1, figsize=(COL, 2.8), sharex=True)
for name in ctrl:
    du = sim[name][1]
    axs[0].plot(t, T0 + du[0], styles[name], color=colors[name], label=labels[name])
    axs[1].plot(t, CL0 + du[1], styles[name], color=colors[name])
    axs[2].plot(t, np.rad2deg(phi0 + du[2]), styles[name], color=colors[name])
for ax in axs:
    ax.axvspan(T_LAP, t[-1], color='#dceaf7', alpha=0.5, lw=0)
axs[0].set_ylabel('$T$ [N]'); axs[1].set_ylabel('$C_L$'); axs[2].set_ylabel(r'$\phi$ [deg]')
axs[2].set_xlabel('$t$ [s]')
axs[0].legend(ncol=3, loc='lower center', bbox_to_anchor=(0.5, 1.0), frameon=False)
save(fig, 'inputs.pdf')

# frequency domain
fig, axs = plt.subplots(2, 1, figsize=(COL, 2.8), sharex=True)
for name in ctrl:
    axs[0].loglog(w, freq[name][1], styles[name], color=colors[name], label=labels[name])
    axs[1].loglog(w, freq[name][0], styles[name], color=colors[name])
for ax in axs:
    ax.axvline(OMEGA, color='k', lw=0.6, ls=':')
axs[0].text(OMEGA * 1.15, 2e-3, r'$\omega_o = V_0/R$', fontsize=7)
axs[0].set_ylabel(r'$|G_W(j\omega)|$ [s]'); axs[0].set_ylim(1e-3, 20)
axs[1].set_ylabel(r'$\bar\sigma(S(j\omega))$'); axs[1].set_xlabel(r'$\omega$ [rad/s]')
axs[1].legend(*axs[0].get_legend_handles_labels(), loc='lower right')
save(fig, 'frequency.pdf')
print('\nfigures saved in', out)


# ---------------- animation ----------------
def make_video():
    import imageio_ffmpeg
    matplotlib.rcParams['animation.ffmpeg_path'] = imageio_ffmpeg.get_ffmpeg_exe()
    vcol = {'PID': '#7f7f7f', 'PP': '#1f77b4', 'LQI': '#d6172f'}
    data = {}
    for name in ctrl:
        x, du = sim[name]
        el = np.rad2deg(np.arctan((H + x[2]) / (R - x[3])) - np.arctan(H / R) - du[2])   # fire in the image
        data[name] = (*orbit_xy(x), x[3], np.rad2deg(x[4]), el)

    plt.rcParams.update({'font.size': 15, 'font.family': 'sans-serif', 'axes.labelsize': 15,
                         'axes.titlesize': 15, 'xtick.labelsize': 13, 'ytick.labelsize': 13,
                         'legend.fontsize': 14, 'mathtext.fontset': 'dejavusans'})
    fig = plt.figure(figsize=(12.8, 7.2), dpi=100)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.15, 1], left=0.075, right=0.985, top=0.90, bottom=0.09,
                          wspace=0.24, hspace=0.45)
    ax = fig.add_subplot(gs[:, 0]); ad = fig.add_subplot(gs[0, 1]); ac = fig.add_subplot(gs[1, 1])

    th = np.linspace(0, 2 * np.pi, 400)
    ax.plot(FIRE[0] + R * np.cos(th), FIRE[1] + R * np.sin(th), 'k:', lw=1)
    ax.plot(*FIRE, marker='*', color='#ff6600', ms=22, mec='k', ls='none')
    ax.text(FIRE[0] - 22, FIRE[1] - 32, 'fire', fontsize=15)
    arrow = FancyArrowPatch((FIRE[0] + 215, FIRE[1] - 70), (FIRE[0] + 215, FIRE[1] + 70),
                            arrowstyle='-|>', mutation_scale=22, color='tab:blue', lw=2)
    ax.add_patch(arrow)
    wind_txt = ax.text(FIRE[0] + 150, FIRE[1] - 105, 'crosswind\n4 m/s', color='tab:blue', fontsize=15)
    ax.set_aspect('equal'); ax.grid(alpha=0.3)
    ax.set_xlim(FIRE[0] - 200, FIRE[0] + 260); ax.set_ylim(FIRE[1] - 200, FIRE[1] + 190)
    ax.set_xlabel('East [m]'); ax.set_ylabel('North [m]')

    ad.set_xlim(0, t[-1]); ad.set_ylim(-11, 11); ad.grid(alpha=0.3)
    ad.set_xlabel('t [s]'); ad.set_ylabel('d [m]'); ad.set_title('Cross-track error', fontsize=15)
    for k in (1, 2):
        ad.axvline(k * T_LAP, color='k', lw=0.6, ls=':')
    ad.axvspan(T_LAP, t[-1], color='#dceaf7', alpha=0.5, lw=0)

    ac.add_patch(Rectangle((-30, -22.5), 60, 45, fill=False, ec='k', lw=1.5))
    ac.plot(0, 0, '+', color='k', ms=12)
    ac.set_xlim(-40, 40); ac.set_ylim(-30, 30); ac.set_aspect('equal'); ac.grid(alpha=0.3)
    ac.set_xlabel('horizontal [deg]'); ac.set_ylabel('vertical [deg]')
    ac.set_title('Fire in the camera image (60° × 45°)', fontsize=15)

    lines = {}
    for name in ctrl:
        lines[name] = (ax.plot([], [], color=vcol[name], lw=2.2, label=labels[name])[0],
                       ax.plot([], [], 'o', color=vcol[name], ms=12, mec='k')[0],
                       ad.plot([], [], color=vcol[name], lw=2.2)[0],
                       ac.plot([], [], 'o', color=vcol[name], ms=13, mec='k')[0])
    ax.legend(loc='upper left', fontsize=14)
    title = fig.suptitle('', fontsize=18, fontweight='bold')

    def update(k):
        lap = min(int(t[k] // T_LAP) + 1, N_LAPS)
        status = 'crosswind ON' if t[k] >= T_LAP else 'no wind (entry error)'
        title.set_text(f'Orbit around the fire  |  t = {t[k]:5.1f} s  |  lap {lap} of {N_LAPS}  |  {status}')
        arrow.set_visible(t[k] >= T_LAP); wind_txt.set_visible(t[k] >= T_LAP)
        k0 = max(0, k - 900)
        for name, (trail, dot, dline, cam) in lines.items():
            xg, yg, dd, az, el = data[name]
            trail.set_data(xg[k0:k + 1], yg[k0:k + 1])
            dot.set_data([xg[k]], [yg[k]])
            dline.set_data(t[:k + 1], dd[:k + 1])
            cam.set_data([az[k]], [el[k]])
        return []

    ani = animation.FuncAnimation(fig, update, frames=range(0, len(t), 10), blit=False)
    ani.save(os.path.join(out, 'orbit_demo.mp4'), writer=animation.FFMpegWriter(
        fps=30, bitrate=2500, extra_args=['-vcodec', 'libx264', '-pix_fmt', 'yuv420p']))
    print('video saved in', out)


if 'video' in sys.argv[1:]:
    make_video()
