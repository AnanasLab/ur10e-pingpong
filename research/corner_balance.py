"""Оценка балансирования мини-мяча на одной движущейся вершине.

Запуск: python3 corner_balance.py (нужны NumPy и SciPy). Работает офлайн.
Сравнение задержек при одном регуляторе. Общие случайные числа во всех сериях.
В каждой из 256 попыток старт с 2 мм от вертикали в случайном направлении
и с нулевой скоростью. Время до первого снимка случайно в пределах кадра.
delay_ms задаёт фиксированное запаздывание от снимка до начала реакции.
lag_ms задаёт дополнительную постоянную времени слежения по ускорению.
model_lag_ms задаёт её значение в прогнозе регулятора.
Частота, шум, запаздывание, доступное ускорение, инерция и начальные условия
задаются как гипотезы. Измерением на стенде оценён только радиус мяча.

Мяч катится без скольжения и без спина вокруг нормали. Контакт точечный,
угол инструмента постоянен. Движение опоры горизонтальное. Ветвь z>0.
В модели нет деформации, потери контакта, люфта и детальной динамики руки.
Ошибка >10 мм считается выходом из рабочей окрестности. В течение 5 с
требуются также ход опоры <=40 мм от старта, скорость <=282 мм/с и RMS
радиального смещения центра относительно опоры <=2 мм за последнюю секунду.
"""
from dataclasses import dataclass, replace
import numpy as np
from scipy.linalg import expm, solve_discrete_are

G, RADIUS, RATE = 9.81, 0.067, 300
DT = 1 / RATE
SHELL = 2 / 3  # I/(m R^2)
TRIALS, SECONDS = 256, 5


@dataclass(frozen=True)
class Case:
    fps: int = 30
    delay_ms: int = 40
    noise_mm: float = 0.25  # Gaussian sigma per axis, independent across frames
    accel: float = 1.0     # m/s^2, Euclidean bound
    inertia: float = SHELL
    lag_ms: float = 0.0
    kick_mm_s: float = 0.0  # optional tangential disturbance at t = 2 s
    model_lag_ms: float = 0.0


def controller():
    # Per axis: relative displacement, relative velocity, tip position, tip velocity.
    b = 1 / (1 + SHELL)
    f = np.zeros((5, 5))
    f[0, 1] = f[2, 3] = f[3, 4] = 1
    f[1, 0], f[1, 4] = b * G / RADIUS, -b
    d = expm(f * DT)
    a, u = d[:4, :4], d[:4, 4]
    costs = np.diag(1 / np.array([.002, .04, .022, .15])**2)
    p = solve_discrete_are(a, u[:, None], costs, np.eye(1))
    gain = u @ p @ a / (1 + u @ p @ u)
    return a, u, gain


A, B, K = controller()


def relative_accel(x, v, a, inertia):
    # r=(x,z), |r|=R. Tangential acceleration is the projection of
    # (-a_x,-a_y,-g) onto r's tangent plane divided by (1 + I/(mR²)).
    # Normal acceleration is -r |r'|²/R². Keep only horizontal components.
    def dot(u, w):
        return (u * w).sum(1, keepdims=True)
    r2 = RADIUS**2
    z = np.sqrt(r2 - dot(x, x))
    vz = -dot(x, v) / z
    tangent = -a + x * ((dot(a, x) + G*z) / r2)
    return tangent / (1 + inertia) - x * ((dot(v, v) + vz*vz) / r2)


def simulate(case, seed=98):
    period = RATE // case.fps
    delay = round(case.delay_ms * RATE / 1000)
    assert period * case.fps == RATE and abs(delay * 1000/RATE - case.delay_ms) < 1e-8
    rng = np.random.default_rng(seed)
    phi = rng.uniform(0, 2*np.pi, TRIALS)
    direction = np.column_stack([np.cos(phi), np.sin(phi)])
    phase = rng.integers(period, size=TRIALS)
    sigma = case.noise_mm * .001
    sensed = np.zeros((delay + 1, TRIALS, 2))
    commands = np.zeros_like(sensed)
    estimate = np.zeros((TRIALS, 2, 4))
    past = np.zeros((TRIALS, 2, 2))
    ar = A[:2, :2]
    forward = np.linalg.matrix_power(ar, delay)
    indices = np.arange(delay)
    weights = np.array([np.linalg.matrix_power(ar, delay-1-i) @ B[:2]
                        for i in indices]).reshape(delay, 2)
    cov = np.diag([.002**2, .004**2])
    process = (0.00027**2) * np.outer([DT/2, 1], [DT/2, 1])
    filt = None
    x, v = .002 * direction, np.zeros_like(direction)
    tip, speed, applied = np.zeros((3, TRIALS, 2))
    follow = 1.0 if not case.lag_ms else -np.expm1(-DT * 1000 / case.lag_ms)
    predicted = np.zeros_like(applied)
    response = (1.0 if not case.model_lag_ms
                else -np.expm1(-DT * 1000 / case.model_lag_ms))
    active = np.ones(TRIALS, dtype=bool)
    mse = np.zeros(TRIALS)
    for t in range(SECONDS * RATE):
        if t == 2 * RATE:
            v[active] += direction[active] * case.kick_mm_s * .001
        i = t % (delay + 1)
        sensed[i] = x + rng.normal(0, sigma, x.shape)
        if t >= delay:
            j = (t - delay) % (delay + 1)
            # The filter at the capture time only sees frames already delivered.
            # Rebuild today's prediction from that state and the command history.
            # Recursively correcting a second unstable predictor amplifies roundoff.
            if (t - delay) % period == 0:
                filt = cov[:, 0] / (cov[0, 0] + sigma**2)
                cov -= np.outer(filt, cov[0])
                for _ in range(period):
                    cov = ar @ cov @ ar.T + process
            update = ((t - delay) % period == phase) & active
            delta = (sensed[j, update] - past[update, :, 0])[:, :, None] * filt
            past[update] += delta
            if update.any():
                u = commands[(j + indices) % len(commands)][:, update, :]
                estimate[update, :, :2] = (past[update] @ forward.T
                                            + np.einsum('tna,ti->nai', u, weights))
        cmd = -estimate @ K
        cmd /= np.maximum(1., np.linalg.norm(cmd, axis=1, keepdims=True)
                          / max(case.accel, 1e-12))
        if not case.accel:
            cmd.fill(0.)
        predicted += response * (cmd - predicted)
        commands[i] = predicted
        if t >= delay:
            past = past @ ar.T + commands[j, :, :, None] * B[:2]
        estimate = estimate @ A.T + predicted[:, :, None] * B
        # Acceleration dynamics in the plant can differ from the predictor.
        applied += follow * (cmd - applied)
        acc = relative_accel(x, v, applied, case.inertia)
        mid = relative_accel(x + .5*DT*v, v + .5*DT*acc, applied, case.inertia)
        x += DT * (v + .5*DT*acc)
        v += DT * mid
        tip += DT * (speed + .5*DT*applied)
        speed += DT * applied
        e2 = (x*x).sum(1)
        active &= ((e2 <= .010**2) & ((tip*tip).sum(1) <= .040**2)
                   & ((speed*speed).sum(1) <= .282**2))
        if t >= (SECONDS-1)*RATE:
            mse += e2 / RATE
        for state in (x, v, tip, speed, applied, estimate, past):
            state[~active] = 0
    return int((active & (mse <= .002**2)).sum())


if __name__ == '__main__':
    base = Case()
    print("fps delay_ms sigma_mm accel_m_s2 inertia lag_ms kick_mm_s model_lag_ms successes trials")
    cases = [replace(base, delay_ms=ms, accel=a)
             for ms in (40, 70, 100, 140) for a in (1., 2.)]
    cases += [replace(base, fps=15, delay_ms=ms) for ms in (40, 140, 180)]
    cases += [replace(base, accel=0.), replace(base, accel=.6),
              replace(base, noise_mm=.50), replace(base, inertia=.4),
              replace(base, lag_ms=15), replace(base, lag_ms=15, model_lag_ms=15),
              replace(base, kick_mm_s=10.)]
    for case in cases:
        print(*vars(case).values(), simulate(case), TRIALS, flush=True)
