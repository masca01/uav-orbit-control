"""MMAE 543 final project: orbit control of a fixed-wing UAV around a fire.

PID, pole placement and LQI, following the steps of the homeworks:
model and linearization, analysis, controllers, simulation and frequency domain.

    python project.py          # results and figures (about 3 s)
    python project.py video    # also the animation of the orbit (about 30 s)

Outputs are written to the folder results/.
"""
import os
import sys
import json
import numpy as np
import sympy as sp
import control as ct
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle
from matplotlib import animation

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, 'results')
FIG = RES
os.makedirs(RES, exist_ok=True)
np.set_printoptions(precision=4, suppress=True, linewidth=150)

# =====================================================================
# Parameters
# =====================================================================
m, S, rho, CD0, K, g = 2.5, 0.55, 1.225, 0.03, 0.05, 9.81   # 2.5 kg foam UAV
V0 = 18.0                    # airspeed [m/s]
R = 150.0                    # orbit radius [m]
H_ORBIT = 80.0               # orbit altitude [m]
N_LAPS = 3
W = 4.0                      # crosswind speed (blowing North) [m/s]
OMEGA = V0 / R               # orbit frequency [rad/s]
T_LAP = 2 * np.pi / OMEGA    # lap time [s]
FIRE = np.array([2000.0, 150.0])
X0 = np.array([-1.0, 0.0, 5.0, 10.0, 0.0])    # entry error: dV, gamma, dh, d, e_chi
U_MIN = np.array([0.0, -0.3, -np.deg2rad(35)])  # input limits: T [N], CL, phi [rad]
U_LIM = np.array([12.0, 1.1, np.deg2rad(35)])

STATES = ['dV', 'gamma', 'dh', 'd', 'e_chi']
INPUTS = ['dT', 'dCL', 'dphi']

# =====================================================================
# Part 1: model, equilibrium (steady turn) and linearization
# =====================================================================
Vs, gam, h, d, e, T, CL, phi, wn, wt = sp.symbols('V gamma h d e_chi T C_L phi w_n w_t')
q = sp.Rational(1, 2) * rho * Vs**2 * S
L_ = q * CL
D_ = q * (CD0 + K * CL**2)
kap = 1 / R
# path coordinates on the orbit: d = radial error (positive inside), e_chi = heading error
f = sp.Matrix([
    (T - D_) / m - g * sp.sin(gam),
    (L_ * sp.cos(phi) - m * g * sp.cos(gam)) / (m * Vs),
    Vs * sp.sin(gam),
    Vs * sp.cos(gam) * sp.sin(e) + wn,
    L_ * sp.sin(phi) / (m * Vs * sp.cos(gam)) - kap * (Vs * sp.cos(gam) * sp.cos(e) + wt) / (1 - kap * d),
])

# equilibrium: level coordinated turn  L cos(phi0) = m g,  L sin(phi0) = m V0^2 / R,  T0 = D0
phi0 = np.arctan(V0**2 / (g * R))
L0 = m * g / np.cos(phi0)
q0 = 0.5 * rho * V0**2 * S
CL0 = L0 / q0
T0 = q0 * (CD0 + K * CL0**2)
u_eq = np.array([T0, CL0, phi0])
sub = {Vs: V0, gam: 0, h: H_ORBIT, d: 0, e: 0, T: T0, CL: CL0, phi: phi0, wn: 0, wt: 0}
f_eq = np.array(f.subs(sub), dtype=float).ravel()
A = np.array(f.jacobian([Vs, gam, h, d, e]).subs(sub), dtype=float)
B = np.array(f.jacobian([T, CL, phi]).subs(sub), dtype=float)
E = np.array(f.jacobian([wn, wt]).subs(sub), dtype=float)     # wind inputs [w_n, w_t]

# "allocation" matrix (like G in HW1): rows of B that the inputs act on
ROWS = [0, 1, 4]                    # V', gamma', e_chi'
M = B[ROWS, :]                      # w = M du  ->  V' = ... + w_V, gamma' = ... + w_g, e_chi' = ... + w_x
M_inv = np.linalg.inv(M)

# tracked outputs y = [V, h, d]
C = np.zeros((3, 5)); C[0, 0] = C[1, 2] = C[2, 3] = 1

# =====================================================================
# Part 2: analysis
# =====================================================================
eig_open = np.linalg.eigvals(A)
rank_ctrb = np.linalg.matrix_rank(ct.ctrb(A, B))
rank_obsv = np.linalg.matrix_rank(ct.obsv(A, C))
A_a = np.block([[A, np.zeros((5, 3))], [-C, np.zeros((3, 3))]])   # xi = [x; z], z' = r - y
B_a = np.vstack([B, np.zeros((3, 3))])
E_a = np.vstack([E, np.zeros((3, 2))])
rank_ctrb_aug = np.linalg.matrix_rank(ct.ctrb(A_a, B_a))

# =====================================================================
# Part 3: controllers  du = -K xi  (xi = [dV, gamma, dh, d, e_chi, z_V, z_h, z_d])
# =====================================================================
# HW4 pattern (s+2)^2 (s+1) divided by 4 (the aircraft is slower than the quadcopter)
POLES_SPD = [-0.5, -0.25]              # (s+0.5)(s+0.25)
POLES_ALT = [-0.5, -0.5, -0.25]        # (s+0.5)^2 (s+0.25)
POLES_LAT = [-0.5, -0.5, -0.25]        # (s+0.5)^2 (s+0.25)
cs, ca, cl = (np.real(np.poly(p)) for p in (POLES_SPD, POLES_ALT, POLES_LAT))
GAINS = dict(spd=dict(kP=cs[1], kI=cs[2]),
             alt=dict(kP=ca[2], kI=ca[3], kD=ca[1]),
             lat=dict(kP=cl[2], kI=cl[3], kD=cl[1]))


def K_virtual(decouple):
    """Gains in the virtual inputs w = [w_V, w_g, w_x] (w = -Kw xi).

    PID (decouple=False): each channel uses only its own output, with the chains
        V' ~ w_V,   h'' ~ V0 w_g,   d'' ~ V0 w_x   (coupling neglected).
    Pole placement (decouple=True): same polynomials, but the feedback also uses the
        states of the coupling terms of A, so the chains are exact (as in HW4)."""
    s, a, l = GAINS['spd'], GAINS['alt'], GAINS['lat']
    Kw = np.zeros((3, 8))
    # speed:    w_V = kP e_V + kI z_V,                     e_V = -dV
    Kw[0, 0], Kw[0, 5] = s['kP'], -s['kI']
    # altitude: w_g = (kP e_h + kI z_h + kD e_h')/V0,     e_h = -dh, e_h' = -V0 gamma
    Kw[1, 2], Kw[1, 1], Kw[1, 6] = a['kP'] / V0, a['kD'], -a['kI'] / V0
    # lateral:  w_x = (kP e_d + kI z_d + kD e_d')/V0,     e_d = -d,  e_d' = -V0 e_chi
    Kw[2, 3], Kw[2, 4], Kw[2, 7] = l['kP'] / V0, l['kD'], -l['kI'] / V0
    if decouple:                      # cancel A(0,0) dV + A(0,1) gamma, A(1,0) dV, A(4,3) d
        Kw[0, 0] += A[0, 0]; Kw[0, 1] += A[0, 1]
        Kw[1, 0] += A[1, 0]
        Kw[2, 3] += A[4, 3]
    return Kw


K_PID = M_inv @ K_virtual(False)
K_PP = M_inv @ K_virtual(True)

# LQI: Bryson's rule on the augmented model
X_MAX = np.array([1.0, np.deg2rad(5), 2.0, 10.0, np.deg2rad(10)])  # dV, gamma, dh, d, e_chi
Z_MAX = np.array([2.0, 4.0, 20.0])                               # z_V, z_h, z_d
U_MAX = np.array([3.0, 0.1, np.deg2rad(20)])                     # dT, dCL, dphi
Q_LQI = np.diag(1 / np.r_[X_MAX, Z_MAX]**2)
R_LQI = np.diag(1 / U_MAX**2)
K_LQI, P_LQI, _ = ct.lqr(A_a, B_a, Q_LQI, R_LQI)
K_LQI = np.asarray(K_LQI)

CTRL = {'PID': K_PID, 'PP': K_PP, 'LQI': K_LQI}
A_CL = {k: A_a - B_a @ Kc for k, Kc in CTRL.items()}
EIG = {k: np.sort_complex(np.linalg.eigvals(Acl)) for k, Acl in A_CL.items()}
EIG_TARGET = np.sort_complex(np.r_[POLES_SPD, POLES_ALT, POLES_LAT])
PP_EIG_ERR = float(np.max(np.abs(EIG['PP'] - EIG_TARGET)))      # "check" of HW4: exact placement


def riccati_lyapunov(Kc, P):
    """HW4 Part 3 with the LQI: V = xi' P xi is a Lyapunov function of the closed loop,
    since Acl' P + P Acl = -(Q + K' R K) < 0 (P from the Riccati equation)."""
    Acl = A_a - B_a @ Kc
    lhs = Acl.T @ P + P @ Acl
    rhs = -(Q_LQI + Kc.T @ R_LQI @ Kc)
    return dict(residual=float(np.abs(lhs - rhs).max()),
                P_min_eig=float(np.linalg.eigvalsh(P).min()),
                Vdot_max_eig=float(np.linalg.eigvalsh((lhs + lhs.T) / 2).max()))


LYAP = riccati_lyapunov(K_LQI, np.asarray(P_LQI))


def lyapunov_channels():
    """HW4 Part 3 for pole placement: the decoupled error chains give companion matrices
    A2 (speed: [z_V, e_V]) and A3 (altitude and lateral: [z, e, e']); solve A' P + P A = -I."""
    s_, a_ = GAINS['spd'], GAINS['alt']
    A2 = np.array([[0, 1], [-s_['kI'], -s_['kP']]])
    A3 = np.array([[0, 1, 0], [0, 0, 1], [-a_['kI'], -a_['kP'], -a_['kD']]])
    P2 = ct.lyap(A2.T, np.eye(2))
    P3 = ct.lyap(A3.T, np.eye(3))
    lam = np.r_[np.linalg.eigvalsh(P2), np.linalg.eigvalsh(P3), np.linalg.eigvalsh(P3)]   # P = blkdiag(P2, P3, P3)
    return dict(A2=A2, A3=A3, P2=P2, P3=P3, eig_P2=np.linalg.eigvalsh(P2), eig_P3=np.linalg.eigvalsh(P3),
                kappa=float(np.sqrt(lam.max() / lam.min())), beta=float(1 / (2 * lam.max())))


LYAP_PP = lyapunov_channels()

# =====================================================================
# Part 4: simulation (linear model), prediction, frequency domain
# =====================================================================
t = np.linspace(0, N_LAPS * T_LAP, 6001)
theta = -np.pi / 2 + OMEGA * t                                   # position angle on the orbit
on = (t >= T_LAP).astype(float)                                  # wind from the second lap
w_n = -W * np.sin(theta) * on                                    # wind normal to the path (inwards)
w_t = W * np.cos(theta) * on                                     # wind along the path


def simulate(Kc, wind=True):
    cl = ct.ss(A_a - B_a @ Kc, E_a, np.eye(8), 0)
    U = np.vstack([w_n, w_t]) * (1.0 if wind else 0.0)
    res = ct.forced_response(cl, t, U, X0=np.r_[X0, np.zeros(3)])
    xi = res.states
    du = -Kc @ xi
    return xi, du


SIM = {k: simulate(Kc) for k, Kc in CTRL.items()}


def wind_to_d(Kc):
    """Closed-loop transfer from [w_n, w_t] to d."""
    return ct.ss(A_a - B_a @ Kc, E_a, np.eye(8)[3:4], 0)


def predicted_amplitude(Kc):
    """Steady sinusoidal response: w_n = Re{i W e^{i theta}}, w_t = Re{W e^{i theta}}."""
    Gj = np.asarray(wind_to_d(Kc)(1j * OMEGA)).reshape(1, 2)
    return float(np.abs(Gj[0, 0] * 1j * W + Gj[0, 1] * W))


def metrics(name):
    xi, du = SIM[name]
    lap1 = t < T_LAP
    lap3 = t >= 2 * T_LAP
    wind = t >= T_LAP
    dd = xi[3]
    big = np.where(np.abs(dd[lap1]) > 2.0)[0]
    return dict(
        settle_d=float(t[lap1][big[-1]]) if len(big) else 0.0,
        overshoot_d=float(max(0.0, -dd[lap1].min())),
        settle_h=float(t[lap1][np.where(np.abs(xi[2][lap1]) > 1.0)[0][-1]]),
        overshoot_h=float(max(0.0, -xi[2][lap1].min())),
        d_max_lap3=float(np.abs(dd[lap3]).max()),
        d_rms_wind=float(np.sqrt(np.mean(dd[wind]**2))),
        d_pred=predicted_amplitude(CTRL[name]),
        h_max_wind=float(np.abs(xi[2][wind]).max()),
        V_max_wind=float(np.abs(xi[0][wind]).max()),
        dT_max=float(np.abs(du[0]).max()), dCL_max=float(np.abs(du[1]).max()),
        dphi_max_deg=float(np.rad2deg(np.abs(du[2]).max())),
        dphi_max_wind_deg=float(np.rad2deg(np.abs(du[2][wind]).max())),
        T_range=[float((T0 + du[0]).min()), float((T0 + du[0]).max())],
        CL_range=[float((CL0 + du[1]).min()), float((CL0 + du[1]).max())],
        phi_range_deg=[float(np.rad2deg(phi0 + du[2]).min()), float(np.rad2deg(phi0 + du[2]).max())],
        within_limits=bool(np.all(u_eq[:, None] + du >= U_MIN[:, None] - 1e-9) and
                           np.all(u_eq[:, None] + du <= U_LIM[:, None] + 1e-9)),
        effort=float(np.trapezoid(np.sum((du / U_MAX[:, None])**2, axis=0), t)),
    )


MET = {k: metrics(k) for k in CTRL}

# frequency domain, in the virtual inputs w (channels speed, altitude, lateral)
B_aw = B_a @ M_inv
W_FREQ = np.logspace(-3, 1.5, 1500)


def loops(Kc):
    Kw = M @ Kc
    Lsys = ct.ss(A_a, B_aw, Kw, 0)                                # loop broken at w
    Lj = np.asarray(Lsys(1j * W_FREQ))                            # (3, 3, nw)
    sig = np.array([np.linalg.svd(np.linalg.inv(np.eye(3) + Lj[:, :, k]), compute_uv=False)[0]
                    for k in range(len(W_FREQ))])
    margins = []
    for k in range(3):
        o = [j for j in range(3) if j != k]
        Lk = np.empty(len(W_FREQ), complex)
        for i in range(len(W_FREQ)):
            Mi = -Lj[:, :, i]
            Lk[i] = -(Mi[k, k] + Mi[k, o] @ np.linalg.solve(np.eye(2) - Mi[np.ix_(o, o)], Mi[o, k]))
        gm, pm, wg, wp = ct.stability_margins(ct.frd(Lk, W_FREQ))[:4]
        margins.append(dict(gm=float(gm) if np.isfinite(gm) and gm > 0 else float('inf'),   # gain factor
                            pm_deg=float(pm), w_c=float(wp)))
    return sig, margins


FREQ = {}
for k_, Kc in CTRL.items():
    sig, mg = loops(Kc)
    gwd = np.asarray(wind_to_d(Kc)(1j * W_FREQ))                 # (1, 2, nw)
    FREQ[k_] = dict(sig=sig, margins=mg, peak_S=float(sig.max()),
                    w_peak=float(W_FREQ[np.argmax(sig)]),
                    GW=np.abs(1j * gwd[0, 0] + gwd[0, 1]),     # d per m/s of wind (both components)
                    GW_orbit=predicted_amplitude(Kc) / W)

# =====================================================================
# Figures
# =====================================================================
plt.rcParams.update({
    'font.family': 'serif', 'font.serif': ['Times New Roman', 'Times', 'DejaVu Serif'],
    'mathtext.fontset': 'stix', 'font.size': 8, 'axes.labelsize': 8, 'legend.fontsize': 7,
    'xtick.labelsize': 7, 'ytick.labelsize': 7, 'lines.linewidth': 1.0,
    'axes.grid': True, 'grid.alpha': 0.3, 'savefig.bbox': 'tight', 'savefig.pad_inches': 0.02})
COL = 3.45
COLORS = {'PID': '#7f7f7f', 'PP': '#1f77b4', 'LQI': '#cc0033'}
STYLES = {'PID': '-', 'PP': '--', 'LQI': '-'}
LABELS = {'PID': 'PID', 'PP': 'Pole placement', 'LQI': 'LQI'}


def save(fig, name):
    fig.savefig(os.path.join(FIG, name))
    plt.close(fig)


def mission_path(ds=2.0):
    """Whole mission (for the schematic): out, n + 1/2 laps, back, half circle home."""
    pts, tags = [], []
    bottom, top = FIRE + [0, -R], FIRE + [0, R]
    for s in np.arange(0, bottom[0], ds):
        pts.append([s, 0.0]); tags.append(0)
    for th in np.arange(-np.pi / 2, -np.pi / 2 + 2 * np.pi * (N_LAPS + 0.5), ds / R):
        pts.append(FIRE + R * np.array([np.cos(th), np.sin(th)])); tags.append(1)
    for s in np.arange(top[0], 0, -ds):
        pts.append([s, 2 * R]); tags.append(2)
    for th in np.arange(np.pi / 2, 3 * np.pi / 2, ds / R):
        pts.append(np.array([0.0, R]) + R * np.array([np.cos(th), np.sin(th)])); tags.append(2)
    return np.array(pts), np.array(tags)


def fig_mission():
    pts, tags = mission_path()
    fig, ax = plt.subplots(figsize=(COL, 1.45))
    ax.plot(pts[tags != 1, 0], pts[tags != 1, 1], '.', ms=0.6, color='0.55')
    ax.plot(pts[tags == 1, 0], pts[tags == 1, 1], '-', color=COLORS['LQI'], lw=1.4, label='studied: orbit')
    ax.plot(0, 0, 'ks', ms=4); ax.text(40, -120, 'launch', fontsize=7)
    ax.plot(*FIRE, marker='*', color='#ff6600', ms=9, mec='k', mew=0.4, ls='none')
    ax.text(FIRE[0] - 330, FIRE[1] - 40, 'fire', fontsize=7)
    ax.text(400, 40, 'outbound', fontsize=7, color='0.4'); ax.text(400, 330, 'return', fontsize=7, color='0.4')
    ax.add_patch(FancyArrowPatch((1450, -110), (1450, 70), arrowstyle='-|>', mutation_scale=8, color='tab:blue'))
    ax.text(1480, -90, f'wind {W:.0f} m/s', fontsize=7, color='tab:blue')
    ax.set_aspect('equal'); ax.set_xlim(-200, 2250); ax.set_ylim(-160, 420)
    ax.set_xlabel('East [m]'); ax.set_ylabel('North [m]')
    ax.legend(loc='center', bbox_to_anchor=(1300, 150), bbox_transform=ax.transData, fontsize=6)
    save(fig, 'mission.pdf')


def orbit_xy(xi):
    """Ground track from the linear simulation (for plotting only)."""
    dV, _, _, dd, ee = xi[:5]
    th = np.zeros_like(t); th[0] = -np.pi / 2
    dt = np.diff(t)
    for i in range(len(t) - 1):
        rate = ((V0 + dV[i]) * np.cos(ee[i]) + w_t[i]) / (R - dd[i])
        th[i + 1] = th[i] + rate * dt[i]
    r = R - dd
    return FIRE[0] + r * np.cos(th), FIRE[1] + r * np.sin(th)


def fig_orbit():
    fig, ax = plt.subplots(figsize=(COL, 2.4))
    thc = np.linspace(0, 2 * np.pi, 400)
    ax.plot(FIRE[0] + R * np.cos(thc), FIRE[1] + R * np.sin(thc), 'k:', lw=0.8, label='orbit')
    for name in CTRL:
        x, y = orbit_xy(SIM[name][0])
        ax.plot(x, y, STYLES[name], color=COLORS[name], label=LABELS[name], lw=0.9)
    ax.plot(*FIRE, marker='*', color='#ff6600', ms=10, mec='k', mew=0.4, ls='none')
    ax.add_patch(FancyArrowPatch((FIRE[0] + 205, FIRE[1] - 60), (FIRE[0] + 205, FIRE[1] + 60),
                                 arrowstyle='-|>', mutation_scale=8, color='tab:blue'))
    ax.text(FIRE[0] + 170, FIRE[1] - 95, 'wind', fontsize=7, color='tab:blue')
    ax.set_aspect('equal'); ax.set_xlabel('East [m]'); ax.set_ylabel('North [m]')
    ax.set_xlim(FIRE[0] - 200, FIRE[0] + 240); ax.set_ylim(FIRE[1] - 190, FIRE[1] + 175)
    ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=4, fontsize=6, frameon=False,
              handlelength=1.6, columnspacing=1.0)
    save(fig, 'orbit.pdf')


def fig_tracking():
    fig, axs = plt.subplots(3, 1, figsize=(COL, 3.2), sharex=True)
    for name in CTRL:
        xi = SIM[name][0]
        axs[0].plot(t, xi[3], STYLES[name], color=COLORS[name], label=LABELS[name])
        axs[1].plot(t, xi[2], STYLES[name], color=COLORS[name])
        axs[2].plot(t, xi[0], STYLES[name], color=COLORS[name])
    for ax in axs:
        ax.axvspan(T_LAP, t[-1], color='#dceaf7', alpha=0.5, lw=0)
        for kk in (1, 2):
            ax.axvline(kk * T_LAP, color='k', lw=0.4, ls=':')
    axs[0].set_ylabel('$d$ [m]'); axs[1].set_ylabel(r'$\Delta h$ [m]'); axs[2].set_ylabel(r'$\Delta V$ [m/s]')
    axs[2].set_xlabel('$t$ [s]')
    axs[0].legend(ncol=3, loc='lower center', bbox_to_anchor=(0.5, 1.0), frameon=False)
    axs[1].text(T_LAP + 3, 3.2, 'crosswind on (laps 2-3)', fontsize=7, color='tab:blue')
    save(fig, 'tracking.pdf')


def fig_inputs():
    fig, axs = plt.subplots(3, 1, figsize=(COL, 2.8), sharex=True)
    for name in CTRL:
        du = SIM[name][1]
        axs[0].plot(t, T0 + du[0], STYLES[name], color=COLORS[name], label=LABELS[name])
        axs[1].plot(t, CL0 + du[1], STYLES[name], color=COLORS[name])
        axs[2].plot(t, np.rad2deg(phi0 + du[2]), STYLES[name], color=COLORS[name])
    for ax in axs:
        ax.axvspan(T_LAP, t[-1], color='#dceaf7', alpha=0.5, lw=0)
    axs[0].set_ylabel('$T$ [N]'); axs[1].set_ylabel('$C_L$'); axs[2].set_ylabel(r'$\phi$ [deg]')
    axs[2].set_xlabel('$t$ [s]')
    axs[0].legend(ncol=3, loc='lower center', bbox_to_anchor=(0.5, 1.0), frameon=False)
    save(fig, 'inputs.pdf')


def fig_freq():
    fig, axs = plt.subplots(2, 1, figsize=(COL, 2.8), sharex=True)
    for name in CTRL:
        axs[0].loglog(W_FREQ, FREQ[name]['GW'], STYLES[name], color=COLORS[name], label=LABELS[name])
        axs[1].loglog(W_FREQ, FREQ[name]['sig'], STYLES[name], color=COLORS[name])
    for ax in axs:
        ax.axvline(OMEGA, color='k', lw=0.6, ls=':')
    axs[0].text(OMEGA * 1.15, 2e-3, r'$\omega_o = V_0/R$', fontsize=7)
    axs[0].set_ylabel(r'$|G_W(j\omega)|$ [s]'); axs[0].set_ylim(1e-3, 20)
    axs[1].set_ylabel(r'$\bar\sigma(S(j\omega))$'); axs[1].set_xlabel(r'$\omega$ [rad/s]')
    h_, l_ = axs[0].get_legend_handles_labels()
    axs[1].legend(h_, l_, loc='lower right')
    save(fig, 'frequency.pdf')


def fig_poles():
    fig, ax = plt.subplots(figsize=(COL, 1.7))
    mk = {'PID': 'o', 'PP': 's', 'LQI': '^'}
    for name in CTRL:
        ev = EIG[name]
        ax.plot(ev.real, ev.imag, mk[name], mfc='none', color=COLORS[name], ms=4, label=LABELS[name])
    ax.plot(EIG_TARGET.real, EIG_TARGET.imag, 'k+', ms=6, label='PID/PP targets')
    ax.axvline(0, color='k', lw=0.5)
    ax.set_xlabel('Re'); ax.set_ylabel('Im'); ax.set_xlim(-2.15, 0.1)
    ax.legend(ncol=4, fontsize=6, loc='lower center', bbox_to_anchor=(0.5, 1.0), frameon=False,
              handletextpad=0.3, columnspacing=1.0)
    save(fig, 'poles.pdf')


def fig_wind():
    """How a constant wind is seen from the orbit: components along and normal to the path."""
    fig, ax = plt.subplots(figsize=(COL, 2.1))
    thc = np.linspace(0, 2 * np.pi, 300)
    ax.plot(np.cos(thc), np.sin(thc), 'k:', lw=0.8)
    ax.plot(0, 0, marker='*', color='#ff6600', ms=10, mec='k', mew=0.4)
    ax.text(-0.2, -0.22, 'fire', fontsize=7)
    th = np.deg2rad(-60)
    p = np.array([np.cos(th), np.sin(th)])
    tvec = np.array([-np.sin(th), np.cos(th)]); nvec = -p
    ax.plot([0, 0.38], [0, 0], color='0.5', lw=0.6)
    ax.plot([0, p[0]], [0, p[1]], color='0.5', lw=0.6)
    arc = np.linspace(0, th, 30)
    ax.plot(0.3 * np.cos(arc), 0.3 * np.sin(arc), 'k', lw=0.6)
    ax.text(0.33, -0.28, r'$\theta$', fontsize=8)
    for v, lab, off in [(tvec, r'$\hat t$ (path)', [0.04, 0.02]), (nvec, r'$\hat n$ (to the fire)', [-0.62, 0.05])]:
        ax.plot([p[0], p[0] + 1.05 * v[0]], [p[1], p[1] + 1.05 * v[1]], color='0.6', lw=0.6, ls='--')
        ax.text(*(p + 1.05 * v + off), lab, fontsize=7, color='0.35')
    kw = dict(arrowstyle='-|>', mutation_scale=9, lw=1.2)
    Wv = np.array([0.0, 0.8])
    wt, wn = Wv @ tvec, Wv @ nvec
    ax.add_patch(FancyArrowPatch(p, p + Wv, color='tab:blue', **kw))
    ax.add_patch(FancyArrowPatch(p, p + wt * tvec, color='#cc0033', **kw))
    ax.add_patch(FancyArrowPatch(p, p + wn * nvec, color='#cc0033', **kw))
    ax.plot([p[0] + wt * tvec[0], p[0] + Wv[0]], [p[1] + wt * tvec[1], p[1] + Wv[1]], ':', color='0.6', lw=0.6)
    ax.plot([p[0] + wn * nvec[0], p[0] + Wv[0]], [p[1] + wn * nvec[1], p[1] + Wv[1]], ':', color='0.6', lw=0.6)
    ax.text(*(p + Wv + [0.05, -0.07]), 'wind $W$', fontsize=7, color='tab:blue')
    ax.text(*(p + wt * tvec + [0.05, -0.08]), r'$w_t=W\cos\theta$', fontsize=7, color='#cc0033')
    ax.text(*(p + wn * nvec + [-0.1, -0.12]), r'$w_n=-W\sin\theta$', fontsize=7, color='#cc0033', ha='right')
    ax.plot(*p, 'ko', ms=4)
    ax.text(p[0] + 0.05, p[1] - 0.13, 'UAV', fontsize=7)
    ax.set_aspect('equal'); ax.set_xlim(-1.1, 1.75); ax.set_ylim(-1.12, 0.75); ax.axis('off')
    save(fig, 'wind.pdf')


def fig_openloop():
    """Open-loop response (as the response analysis of HW3): offset only, and wind only."""
    tt = np.linspace(0, N_LAPS * T_LAP, 3001)
    th = -np.pi / 2 + OMEGA * tt
    ol = ct.ss(A, E, np.eye(5)[3:4], 0)
    r1 = ct.forced_response(ol, tt, np.zeros((2, len(tt))), X0=[0, 0, 0, 10.0, 0])
    r2 = ct.forced_response(ol, tt, np.vstack([-W * np.sin(th), W * np.cos(th)]), X0=np.zeros(5))
    fig, axs = plt.subplots(2, 1, figsize=(COL, 2.1), sharex=True)
    axs[0].plot(tt, np.squeeze(r1.outputs), 'k')
    axs[0].set_ylabel('$d$ [m]'); axs[0].set_title('10 m offset, no wind', fontsize=7)
    axs[1].plot(tt, np.squeeze(r2.outputs), color='tab:blue')
    axs[1].set_ylabel('$d$ [m]'); axs[1].set_title(f'no offset, {W:.0f} m/s crosswind', fontsize=7)
    axs[1].set_xlabel('$t$ [s]')
    for ax in axs:
        for kk in (1, 2):
            ax.axvline(kk * T_LAP, color='k', lw=0.4, ls=':')
    fig.tight_layout(h_pad=0.4)
    save(fig, 'openloop.pdf')


def fig_camera():
    """Camera geometry in the vertical plane through the fire (nominal orbit)."""
    fig, ax = plt.subplots(figsize=(COL, 1.6))
    ax.plot([-15, R + 30], [0, 0], color='0.5', lw=0.8)
    ax.plot(0, 0, marker='*', color='#ff6600', ms=11, mec='k', mew=0.4)
    ax.text(-12, -16, 'fire', fontsize=7)
    xa, ya = R, H_ORBIT
    dep = np.arctan(H_ORBIT / R)
    half = np.deg2rad(22.5)
    Llos = np.hypot(R, H_ORBIT)
    ax.plot([xa, 0], [ya, 0], '-', color='#cc0033', lw=1.0)
    for a_ in (dep - half, dep + half):
        ax.plot([xa, xa - 120 * np.cos(a_)], [ya, ya - 120 * np.sin(a_)], ':', color='#cc0033', lw=0.8)
    wing = 20
    ax.plot([xa - wing * np.cos(phi0), xa + wing * np.cos(phi0)],
            [ya - wing * np.sin(phi0), ya + wing * np.sin(phi0)], 'k', lw=2.4)
    ax.plot([xa, xa + 32], [ya, ya], 'k--', lw=0.5)
    ax.text(xa + 8, ya + 9, rf'bank $\phi_0={np.rad2deg(phi0):.1f}^\circ$', fontsize=7)
    ax.text(8, 8, rf'line of sight {np.rad2deg(dep):.1f}$^\circ$ down', fontsize=6.5, color='#cc0033',
            rotation=np.rad2deg(dep), rotation_mode='anchor')
    ax.text(25, 88, r'field of view $\pm22.5^\circ$', fontsize=6.5, color='#cc0033')
    ax.annotate('', xy=(0, -28), xytext=(R, -28), arrowprops=dict(arrowstyle='<->', lw=0.6))
    ax.text(R / 2 - 20, -42, f'R = {R:.0f} m', fontsize=7)
    ax.annotate('', xy=(R + 22, 0), xytext=(R + 22, H_ORBIT), arrowprops=dict(arrowstyle='<->', lw=0.6))
    ax.text(R + 26, H_ORBIT / 2 - 4, f'{H_ORBIT:.0f} m', fontsize=7)
    ax.set_aspect('equal'); ax.set_xlim(-25, R + 70); ax.set_ylim(-48, H_ORBIT + 22)
    ax.axis('off')
    save(fig, 'camera.pdf')


# =====================================================================
# Output
# =====================================================================
def tojson(x):
    if isinstance(x, dict):
        return {str(k): tojson(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [tojson(v) for v in x]
    if isinstance(x, np.ndarray):
        return tojson(x.tolist())
    if isinstance(x, (complex, np.complexfloating)):
        return [float(np.real(x)), float(np.imag(x))]
    if isinstance(x, (np.floating, np.integer)):
        return float(x)
    return x


def main():
    for fn in (fig_mission, fig_orbit, fig_tracking, fig_inputs, fig_freq, fig_poles, fig_openloop, fig_camera,
               fig_wind):
        fn()
    out = dict(
        u_eq=u_eq, phi0_deg=np.rad2deg(phi0), f_eq=f_eq, A=A, B=B, E=E, M=M,
        eig_open=eig_open, rank_ctrb=rank_ctrb, rank_obsv=rank_obsv, rank_ctrb_aug=rank_ctrb_aug,
        gains=GAINS, K_PID=K_PID, K_PP=K_PP, K_LQI=K_LQI,
        eig=EIG, eig_target=EIG_TARGET, pp_eig_err=PP_EIG_ERR, lyap_lqi=LYAP, lyap_pp=LYAP_PP, metrics=MET,
        K_virtual_PID=K_virtual(False), K_virtual_PP=K_virtual(True),
        freq={k: dict(peak_S=v['peak_S'], w_peak=v['w_peak'], margins=v['margins'],
                      GW_orbit=v['GW_orbit']) for k, v in FREQ.items()},
        T_lap=T_LAP, omega=OMEGA)
    with open(os.path.join(RES, 'results.json'), 'w') as fh:
        json.dump(tojson(out), fh, indent=1)
    print('equilibrium u_eq [T, CL, phi]:', u_eq, ' phi0 [deg]:', np.rad2deg(phi0), ' f(eq) =', f_eq)
    print('A =\n', A, '\nB =\n', B, '\nE =\n', E, '\nM =\n', M)
    print('open-loop eigenvalues:', np.sort_complex(eig_open))
    print('rank ctrb', rank_ctrb, ' rank obsv', rank_obsv, ' rank ctrb aug', rank_ctrb_aug)
    print('PID/PP gains:', GAINS)
    for k_, Kc in CTRL.items():
        print(f'K_{k_} =\n', Kc)
        print(' eig:', EIG[k_])
        print(' metrics:', {a: (round(b, 3) if isinstance(b, float) else b) for a, b in MET[k_].items()})
        print(' freq: peak sigma(S) %.2f at %.3f rad/s, |G_W(j w_o)| = %.3f' % (
            FREQ[k_]['peak_S'], FREQ[k_]['w_peak'], FREQ[k_]['GW_orbit']))
        for ch, mg in zip(['speed', 'altitude', 'lateral'], FREQ[k_]['margins']):
            print('   %-8s GM (gain factor) %6.3f  PM %6.1f deg  wc %.3f' % (ch, mg['gm'], mg['pm_deg'], mg['w_c']))
    print('PP eigenvalue error vs targets:', PP_EIG_ERR)
    print('LQI Riccati-Lyapunov check:', LYAP)
    print('PP channel Lyapunov (HW4 Part 3):', {k: v for k, v in LYAP_PP.items()})
    print('virtual gains PID\n', K_virtual(False), '\nvirtual gains PP\n', K_virtual(True))


# =====================================================================
# Animation of the orbit (presentation demo)
# =====================================================================
VCOLORS = {'PID': '#7f7f7f', 'PP': '#1f77b4', 'LQI': '#d6172f'}
STRIDE = 10                     # 10 samples (0.26 s of flight) per frame -> about 8x real time
FPS = 30


def camera_angles(xi, du):
    """Approximate image angles of the fire [deg]: vertical from the bank-angle change and the
    viewing-angle change, horizontal from the heading error (the camera is fixed to the airframe)."""
    dV, gam, dh, dd, ee = xi[:5]
    el = np.rad2deg(np.arctan((H_ORBIT + dh) / (R - dd)) - np.arctan(H_ORBIT / R) - du[2])
    az = np.rad2deg(ee)
    return az, el


def make_video():
    import imageio_ffmpeg
    matplotlib.rcParams['animation.ffmpeg_path'] = imageio_ffmpeg.get_ffmpeg_exe()
    data = {}
    for m in CTRL:
        xi, du = SIM[m]
        x, y = orbit_xy(xi)
        az, el = camera_angles(xi, du)
        data[m] = dict(x=x, y=y, d=xi[3], az=az, el=el)
    frames = range(0, len(t), STRIDE)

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

    art = {}
    for m in CTRL:
        c = VCOLORS[m]
        art[m] = dict(
            trail=ax.plot([], [], color=c, lw=2.2, label=LABELS[m])[0],
            dot=ax.plot([], [], 'o', color=c, ms=12, mec='k')[0],
            d=ad.plot([], [], color=c, lw=2.2)[0],
            cam=ac.plot([], [], 'o', color=c, ms=13, mec='k')[0])
    ax.legend(loc='upper left', fontsize=14)
    title = fig.suptitle('', fontsize=18, fontweight='bold')

    def update(k):
        lap = min(int(t[k] // T_LAP) + 1, N_LAPS)
        wind = 'crosswind ON' if t[k] >= T_LAP else 'no wind (entry error)'
        title.set_text(f'Orbit around the fire  |  t = {t[k]:5.1f} s  |  lap {lap} of {N_LAPS}  |  {wind}')
        arrow.set_visible(t[k] >= T_LAP); wind_txt.set_visible(t[k] >= T_LAP)
        k0 = max(0, k - 900)                                   # trail of the last ~23 s
        for m, a in art.items():
            D = data[m]
            a['trail'].set_data(D['x'][k0:k + 1], D['y'][k0:k + 1])
            a['dot'].set_data([D['x'][k]], [D['y'][k]])
            a['d'].set_data(t[:k + 1], D['d'][:k + 1])
            a['cam'].set_data([D['az'][k]], [D['el'][k]])
        return []

    ani = animation.FuncAnimation(fig, update, frames=frames, blit=False)
    path = os.path.join(RES, 'orbit_demo.mp4')
    ani.save(path, writer=animation.FFMpegWriter(fps=FPS, bitrate=2500,
             extra_args=['-vcodec', 'libx264', '-pix_fmt', 'yuv420p']))
    update(int(np.searchsorted(t, 2.4 * T_LAP)))
    fig.savefig(os.path.join(RES, 'orbit_demo_poster.png'), dpi=100)
    print('saved', path)


if __name__ == '__main__':
    main()
    if 'video' in sys.argv[1:]:
        make_video()
