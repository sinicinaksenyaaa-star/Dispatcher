# streamlit_app.py — Пульт диспетчера (встречное движение и разъезды)
import time

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st


# Базовые функции симуляции

def braking_distance_to_speed(v_cur, v_tgt, a_br):
    if v_cur <= v_tgt:
        return 0.0
    return (v_cur ** 2 - v_tgt ** 2) / (2 * abs(a_br))


def get_speed_limit(s, limits):
    for s1, s2, v_lim in limits:
        if s1 <= s < s2:
            return v_lim
    return 0.0


def get_speed_limit_for_tail(s_tail, limits):
    if s_tail < 0:
        return 999.0
    for s1, s2, v_lim in limits:
        if s1 <= s_tail < s2:
            return v_lim
    return 999.0


def find_next_static_restriction(s_head, v_cur, limits, s_stop):
    best_dist = s_stop - s_head
    best_v = 0.0
    for s1, s2, v_lim in limits:
        if s1 > s_head and v_lim < v_cur:
            d = s1 - s_head
            if d < best_dist:
                best_dist = d
                best_v = v_lim
    return best_dist, best_v


def speed_after_step(v, a, ds_step):
    v2 = v ** 2 + 2 * a * ds_step
    return np.sqrt(v2) if v2 > 0 else 0.0


class LeadingTrajectory:
    def __init__(self, df):
        self.t = df['t_абс_с'].to_numpy()
        self.s_h = df['s_голова_м'].to_numpy()
        self.s_t = df['s_хвост_м'].to_numpy()
        self.v = df['v_м/с'].to_numpy()
        self.t_min = self.t[0]
        self.t_max = self.t[-1]
        self.s_h_final = self.s_h[-1]
        self.s_t_final = self.s_t[-1]

    def at(self, t):
        if t <= self.t_min:
            return self.s_h[0], self.s_t[0], 0.0
        if t >= self.t_max:
            return self.s_h_final, self.s_t_final, 0.0
        sh = float(np.interp(t, self.t, self.s_h))
        st = float(np.interp(t, self.t, self.s_t))
        v = float(np.interp(t, self.t, self.v))
        return sh, st, v


def simulate_train(train_id, t_start, cfg, direction=1, stations=None, leading=None, max_steps=100000):
    a_acc = cfg['a_acc']
    a_brake = cfg['a_brake']
    L_train = cfg['L_train']
    ds = cfg['ds']
    safety_margin = cfg['safety_margin']
    COAST_MIN = cfg['COAST_MIN']
    S_stop = cfg['S_stop']
    speed_limits_ms = cfg['speed_limits_ms']
    MIN_DIST_TO_LEAD = cfg['MIN_DIST_TO_LEAD']

    if direction == 1:
        s_head = 0.0
        s_target = S_stop
    else:
        s_head = S_stop
        s_target = 0.0

    s_tail = s_head - direction * L_train
    v = 0.0
    t_abs = float(t_start)
    last_powered = None
    time_in_neutral = 0.0
    results = []
    step = 0

    while step < max_steps:
        dist_to_end = abs(s_target - s_head)
        if dist_to_end < 1e-3:
            break

        v_lim_head = get_speed_limit(s_head, speed_limits_ms)
        v_lim_tail = get_speed_limit_for_tail(
            s_tail if direction == 1 else s_head, speed_limits_ms
        )
        v_limit_eff = min(v_lim_head, v_lim_tail)

        # Статическое ограничение впереди
        if direction == 1:
            dist_static, v_tgt_static = find_next_static_restriction(
                s_head, v, speed_limits_ms, s_target
            )
        else:
            # Для обратного движения ищем ограничение позади (ближайшее меньшее s)
            best_dist = dist_to_end
            best_v = 0.0
            for s1, s2, v_lim in speed_limits_ms:
                if s2 < s_head and v_lim < v:
                    d = s_head - s2
                    if d < best_dist:
                        best_dist = d
                        best_v = v_lim
            dist_static, v_tgt_static = best_dist, best_v

        # Встречное/попутное ограничение от других поездов (передаётся через leading)
        dyn_active = False
        active_restriction = 'статическое'
        if leading is not None:
            sh_l, st_l, v_l = leading.at(t_abs)
            # Для встречного движения: если головы сближаются — тормозим до 0
            if direction == -1:
                D = s_head - st_l
                if D > 0 and v > v_l:
                    dist_dyn = max(D - MIN_DIST_TO_LEAD, 0.0)
                    v_tgt_dyn = 0.0
                    dyn_active = True
            else:
                D = st_l - s_head
                if D > 0 and v > v_l:
                    dist_dyn = max(D - MIN_DIST_TO_LEAD, 0.0)
                    v_tgt_dyn = v_l
                    dyn_active = True
            if D > 0 and D < 3 * MIN_DIST_TO_LEAD:
                v_limit_eff = min(v_limit_eff, v_l)

        s_brake_static = braking_distance_to_speed(v, v_tgt_static, a_brake)
        if dyn_active:
            s_brake_dyn = braking_distance_to_speed(v, v_tgt_dyn, a_brake)
            slack_static = dist_static - s_brake_static
            slack_dyn = dist_dyn - s_brake_dyn
            if slack_dyn < slack_static:
                dist_to_target, v_target, s_brake_needed = dist_dyn, v_tgt_dyn, s_brake_dyn
                active_restriction = 'другой поезд'
            else:
                dist_to_target, v_target, s_brake_needed = dist_static, v_tgt_static, s_brake_static
        else:
            dist_to_target, v_target, s_brake_needed = dist_static, v_tgt_static, s_brake_static

        need_brake_prep = dist_to_target <= s_brake_needed + v * COAST_MIN + safety_margin
        need_brake_now = dist_to_target <= s_brake_needed + safety_margin

        if need_brake_now:
            if last_powered == 'разгон' and time_in_neutral < COAST_MIN:
                mode, a = 'выбег', 0.0
            else:
                mode, a = 'торможение', a_brake
        elif need_brake_prep:
            if last_powered == 'разгон':
                mode, a = 'выбег', 0.0
            else:
                mode, a = 'равномерно', 0.0
        elif v >= v_limit_eff - 0.01:
            mode, a = 'равномерно', 0.0
        elif last_powered == 'торможение' and time_in_neutral < COAST_MIN:
            mode, a = 'выбег', 0.0
        else:
            mode, a = 'разгон', a_acc

        v_new = speed_after_step(v, a, ds)
        if v_new > v_limit_eff:
            v_new = v_limit_eff
        if v_new < 0:
            v_new = 0.0

        v_avg = (v + v_new) / 2
        if v_avg > 0.01:
            dt_step = ds / v_avg
        else:
            if a > 0:
                dt_step = np.sqrt(2 * ds / a)
                v_new = a * dt_step
            else:
                break

        if mode == 'разгон':
            last_powered, time_in_neutral = 'разгон', 0.0
        elif mode == 'торможение':
            last_powered, time_in_neutral = 'торможение', 0.0
        else:
            time_in_neutral += dt_step

        results.append({
            'поезд': train_id,
            'направление': direction,
            'шаг': step,
            't_абс_с': t_abs,
            't_от_старта_с': t_abs - t_start,
            's_голова_м': s_head,
            's_хвост_м': s_tail,
            'v_м/с': v,
            'v_км/ч': v * 3.6,
            'a_м/с²': a,
            'режим': mode,
            'v_огр_эфф_км/ч': v_limit_eff * 3.6,
            'тормозной_путь_м': s_brake_needed,
            'расст_до_цели_м': dist_to_target,
            'v_цель_км/ч': v_target * 3.6,
            'активное_огр': active_restriction,
            't_в_нейтрали_с': time_in_neutral,
            'dt_шага_с': dt_step,
        })

        t_abs += dt_step
        s_head += direction * ds
        s_tail = s_head - direction * L_train
        v = v_new
        step += 1

    return pd.DataFrame(results)


def run_group(cfg, directions, stations):
    all_dfs = []
    for train_id in range(1, cfg['N_TRAINS'] + 1):
        t_start = (train_id - 1) * cfg['HEADWAY_SEC']
        dirn = directions[train_id - 1]
        # Передаём ближайший встречный/попутный поезд для ограничения
        leading_traj = None
        if all_dfs:
            # Для простоты берём предыдущий поезд как ограничитель
            leading_traj = LeadingTrajectory(all_dfs[-1])
        df_i = simulate_train(train_id, t_start, cfg, direction=dirn,
                              stations=stations, leading=leading_traj)
        all_dfs.append(df_i)
    df_all = pd.concat(all_dfs, ignore_index=True) if all_dfs else pd.DataFrame()
    return all_dfs, df_all


# Интерфейс

st.set_page_config(layout="wide", page_title="Пульт диспетчера")

MODE_COLORS = {
    'разгон': '#2ca02c',
    'равномерно': '#1f77b4',
    'выбег': '#7f7f7f',
    'торможение': '#d62728',
}
TRAIN_COLORS = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd',
                '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf']

st.sidebar.header("Параметры сценария")

N_TRAINS = st.sidebar.slider("Количество поездов", 1, 8, 4)
HEADWAY_SEC = st.sidebar.number_input("Интервал отправления (секунд)", 60, 3600, 600, 30)
MIN_DIST_TO_LEAD = st.sidebar.number_input("Минимальная дистанция (метров)", 100, 5000, 800, 50)
COAST_MIN = st.sidebar.number_input("Длительность выбега (секунд)", 0, 120, 45, 5)

with st.sidebar.expander("Дополнительные параметры"):
    a_acc = st.number_input("Ускорение (м/с²)", 0.005, 0.5, 0.03, 0.005, format="%.3f")
    a_brake = st.number_input("Торможение (м/с²)", -0.5, -0.01, -0.1, 0.01, format="%.3f")
    L_train = st.number_input("Длина поезда (метров)", 100, 3000, 1000, 50)
    ds = st.number_input("Шаг расчёта по пути (метров)", 10, 200, 50, 10)
    safety_margin = st.number_input("Запас тормозного пути (метров)", 0, 1000, 100, 10)
    S_stop = st.number_input("Общая длина маршрута (метров)", 1000, 100000, 30000, 500)

# Направления поездов и станции
st.sidebar.subheader("Направления движения")
directions = []
for i in range(1, N_TRAINS + 1):
    dir_label = st.sidebar.selectbox(
        f"Поезд №{i}",
        options=[1, -1],
        format_func=lambda x: "Вперёд (0 → S)" if x == 1 else "Назад (S → 0)",
        key=f"dir_{i}"
    )
    directions.append(dir_label)

st.sidebar.subheader("Станции (разъездные пункты)")
default_stations = pd.DataFrame(
    [(5000, "Станция А"), (12000, "Станция Б"), (22000, "Станция В")],
    columns=["Координата, м", "Название"]
)
stations_df = st.sidebar.data_editor(
    default_stations, num_rows="dynamic",
    key="stations_editor", use_container_width=True
)
stations = [(int(r["Координата, м"]), str(r["Название"]))
            for _, r in stations_df.iterrows()]

st.sidebar.subheader("Ограничения скорости по участкам")
default_limits = pd.DataFrame(
    [(0, 5000, 80), (5000, 8000, 40), (8000, 18000, 80),
     (18000, 22000, 60), (22000, 30000, 80)],
    columns=["Начало, м", "Конец, м", "Скорость, км/ч"]
)
limits_df = st.sidebar.data_editor(
    default_limits, num_rows="dynamic",
    key="limits_editor", use_container_width=True
)

speed_limits_kmh = [
    (int(r["Начало, м"]), int(r["Конец, м"]), float(r["Скорость, км/ч"]))
    for _, r in limits_df.iterrows()
]
speed_limits_ms = [(s1, s2, v / 3.6) for s1, s2, v in speed_limits_kmh]

cfg = {
    'a_acc': a_acc, 'a_brake': a_brake, 'L_train': L_train, 'ds': ds,
    'safety_margin': safety_margin, 'COAST_MIN': COAST_MIN, 'S_stop': S_stop,
    'speed_limits_ms': speed_limits_ms, 'MIN_DIST_TO_LEAD': MIN_DIST_TO_LEAD,
    'N_TRAINS': N_TRAINS, 'HEADWAY_SEC': HEADWAY_SEC,
}

cfg_hash = hash(str(sorted(cfg.items())) + str(speed_limits_kmh) + str(directions) + str(stations))
if st.session_state.get('cfg_hash') != cfg_hash or 'all_dfs' not in st.session_state:
    with st.spinner("Выполняется расчёт движения поездов..."):
        all_dfs, df_all = run_group(cfg, directions, stations)
    st.session_state['all_dfs'] = all_dfs
    st.session_state['df_all'] = df_all
    st.session_state['cfg_hash'] = cfg_hash
    st.session_state['t_cur'] = 0.0
    st.session_state['t_slider_widget'] = 0.0
    st.session_state['t_input_widget'] = 0.0

all_dfs = st.session_state['all_dfs']
df_all = st.session_state['df_all']

if df_all.empty:
    st.warning("Расчёт пуст — проверьте параметры маршрута и ограничений.")
    st.stop()

t_max_global = float(df_all['t_абс_с'].max())


def state_at_t_smooth(df_i, t):
    if df_i.empty:
        return None
    ts = df_i['t_абс_с'].to_numpy()
    if t <= ts[0]:
        return df_i.iloc[0].copy()
    if t >= ts[-1]:
        return df_i.iloc[-1].copy()
    idx = np.searchsorted(ts, t)
    t0, t1 = ts[idx - 1], ts[idx]
    if t1 <= t0:
        return df_i.iloc[idx]
    frac = (t - t0) / (t1 - t0)
    r0 = df_i.iloc[idx - 1]
    r1 = df_i.iloc[idx]
    row = r0.copy()
    for col in ['s_голова_м', 's_хвост_м', 'v_м/с', 'v_км/ч', 'a_м/с²',
                'расст_до_цели_м', 'тормозной_путь_м', 'v_огр_эфф_км/ч',
                't_в_нейтрали_с']:
        try:
            row[col] = r0[col] + (r1[col] - r0[col]) * frac
        except Exception:
            pass
    return row


st.markdown("## Воспроизведение движения")

if 't_cur' not in st.session_state:
    st.session_state['t_cur'] = 0.0
if 't_slider_widget' not in st.session_state:
    st.session_state['t_slider_widget'] = float(st.session_state['t_cur'])
if 't_input_widget' not in st.session_state:
    st.session_state['t_input_widget'] = float(st.session_state['t_cur'])


def sync_time(source_key):
    val = float(st.session_state[source_key])
    st.session_state['t_cur'] = val
    if source_key == 't_slider_widget':
        st.session_state['t_input_widget'] = val
    else:
        st.session_state['t_slider_widget'] = val


c1, c2, c3, c4, c5 = st.columns([1, 1.2, 2.2, 1.3, 1.5])

if c1.button("Пауза / Пуск", use_container_width=True):
    st.session_state['playing'] = not st.session_state.get('playing', False)

speed_factor = c2.selectbox("Скорость воспроизведения", [1, 5, 20, 60, 200], index=2)

c3.slider(
    "Время моделирования (секунд)",
    0.0, t_max_global,
    step=1.0,
    key="t_slider_widget",
    on_change=sync_time,
    args=("t_slider_widget",)
)

c4.number_input(
    "Ввести время вручную (с)",
    min_value=0.0,
    max_value=float(t_max_global),
    step=1.0,
    format="%.1f",
    key="t_input_widget",
    on_change=sync_time,
    args=("t_input_widget",)
)

t_cur = float(st.session_state['t_cur'])
c5.metric("Текущее время (минут)", f"{t_cur / 60:.1f}")

st.markdown("## Схема маршрута (двухпутная с разъездами)")

n_trains = len(all_dfs)
total_height = max(280, 80 + 60 * n_trains)

fig_track = go.Figure()

# Фон ограничений скорости
for s1, s2, v in speed_limits_kmh:
    color = 'rgba(255, 80, 80, 0.12)' if v < 80 else 'rgba(100, 160, 255, 0.08)'
    fig_track.add_vrect(x0=s1 / 1000, x1=s2 / 1000,
                        fillcolor=color, line_width=0,
                        annotation_text=f"{v:.0f} км/ч",
                        annotation_position="top",
                        annotation_font_size=10, annotation_font_color="#cccccc")

# Станции (вертикальные линии)
for s_st, name in stations:
    fig_track.add_vline(x=s_st / 1000, line_color='#888888', line_dash='dash',
                        opacity=0.5)
    fig_track.add_annotation(x=s_st / 1000, y=n_trains + 0.4,
                             text=name, showarrow=False,
                             font=dict(color='#cccccc', size=10))

# Два пути: верхний для направления "вперёд", нижний для "назад"
for idx_tr, df_i in enumerate(all_dfs):
    tid = idx_tr + 1
    # Каждый поезд на своей дорожке, но со сдвигом по вертикали
    y_center = n_trains - tid * 0.6
    row = state_at_t_smooth(df_i, t_cur)
    if row is None:
        continue

    s_h = float(row['s_голова_м']) / 1000.0
    s_t = float(row['s_хвост_м']) / 1000.0
    v_kmh = float(row['v_км/ч'])
    mode = row['режим']
    dirn = int(row['направление'])
    color = MODE_COLORS.get(mode, '#888888')
    train_color = TRAIN_COLORS[(tid - 1) % len(TRAIN_COLORS)]

    # Поезд
    if abs(s_h - s_t) > 0.001:
        n_cars = max(3, min(10, int(round(abs(s_h - s_t) / 0.25))))
        car_len = (s_h - s_t) / n_cars
        for k in range(n_cars):
            x0 = s_t + k * car_len if dirn == 1 else s_h + k * car_len
            x1 = x0 + car_len * 0.88
            is_loco = (k == n_cars - 1)
            fig_track.add_shape(
                type="rect",
                x0=min(x0, x1), x1=max(x0, x1),
                y0=y_center - 0.2, y1=y_center + 0.2,
                fillcolor=train_color if is_loco else color,
                line=dict(color='white', width=1),
                opacity=0.95 if is_loco else 0.75
            )
        # Стрелка направления
        if dirn == 1:
            fig_track.add_annotation(
                x=s_h + 0.25, y=y_center,
                ax=s_h + 0.02, ay=y_center,
                xref="x", yref="y", axref="x", ayref="y",
                showarrow=True, arrowhead=2, arrowsize=1.4,
                arrowcolor=train_color, arrowwidth=2
            )
        else:
            fig_track.add_annotation(
                x=s_t - 0.25, y=y_center,
                ax=s_t - 0.02, ay=y_center,
                xref="x", yref="y", axref="x", ayref="y",
                showarrow=True, arrowhead=2, arrowsize=1.4,
                arrowcolor=train_color, arrowwidth=2
            )

    # Подпись
    fig_track.add_annotation(
        x=-1.0, y=y_center,
        text=f"<b>№{tid} {'→' if dirn == 1 else '←'}</b><br>"
             f"{v_kmh:.0f} км/ч · {mode}",
        showarrow=False,
        font=dict(color='white', size=11),
        align='left', xanchor='left',
        bgcolor='rgba(20,20,30,0.8)',
        bordercolor=train_color, borderwidth=1, borderpad=3
    )

fig_track.update_layout(
    height=total_height,
    xaxis_title="Пройденный путь (километры)",
    yaxis=dict(visible=False, range=[-0.5, n_trains + 0.6]),
    showlegend=False,
    margin=dict(l=180, r=40, t=40, b=40),
    plot_bgcolor='rgba(10,10,15,1)',
    paper_bgcolor='rgba(10,10,15,1)',
    font=dict(color='white')
)
fig_track.update_xaxes(range=[-1.0, S_stop / 1000 + 1.0],
                       gridcolor='rgba(255,255,255,0.1)')
st.plotly_chart(fig_track, use_container_width=True)

st.markdown("## Графики движения (накоплено до текущего времени)")
df_upto = df_all[df_all['t_абс_с'] <= t_cur]

fig = make_subplots(
    rows=2, cols=2,
    subplot_titles=(
        "Скорость поездов в зависимости от пути",
        "Скорость поездов во времени",
        "Путь-время (сплошная — голова, пунктир — хвост)",
        "Дистанция между соседними поездами"
    )
)

for tid, df_i in enumerate(all_dfs, 1):
    d = df_upto[df_upto['поезд'] == tid]
    if d.empty:
        continue
    c = TRAIN_COLORS[(tid - 1) % len(TRAIN_COLORS)]
    fig.add_trace(go.Scatter(x=d['s_голова_м'] / 1000, y=d['v_км/ч'],
                             mode='lines', name=f"Поезд №{tid}",
                             line=dict(color=c, width=2)),
                  row=1, col=1)
    fig.add_trace(go.Scatter(x=d['t_абс_с'] / 60, y=d['v_км/ч'],
                             mode='lines', name=f"Поезд №{tid}",
                             line=dict(color=c, width=2),
                             showlegend=False),
                  row=1, col=2)
    fig.add_trace(go.Scatter(x=d['t_абс_с'] / 60, y=d['s_голова_м'] / 1000,
                             mode='lines', name=f"Поезд №{tid} — голова",
                             line=dict(color=c, width=2),
                             showlegend=False),
                  row=2, col=1)
    fig.add_trace(go.Scatter(x=d['t_абс_с'] / 60, y=d['s_хвост_м'] / 1000,
                             mode='lines', name=f"Поезд №{tid} — хвост",
                             line=dict(color=c, width=1.5, dash='dot'),
                             showlegend=False),
                  row=2, col=1)

fig.update_layout(height=750, margin=dict(l=20, r=20, t=60, b=30),
                  plot_bgcolor='rgba(10,10,15,1)', paper_bgcolor='rgba(10,10,15,1)',
                  font=dict(color='white'))
fig.update_xaxes(title_text="Путь (км)", row=1, col=1, gridcolor='rgba(255,255,255,0.1)')
fig.update_xaxes(title_text="Время (мин)", row=1, col=2, gridcolor='rgba(255,255,255,0.1)')
fig.update_xaxes(title_text="Время (мин)", row=2, col=1, gridcolor='rgba(255,255,255,0.1)')
fig.update_xaxes(title_text="Время (мин)", row=2, col=2, gridcolor='rgba(255,255,255,0.1)')
fig.update_yaxes(title_text="Скорость (км/ч)", row=1, col=1, gridcolor='rgba(255,255,255,0.1)')
fig.update_yaxes(title_text="Скорость (км/ч)", row=1, col=2, gridcolor='rgba(255,255,255,0.1)')
fig.update_yaxes(title_text="Путь (км)", row=2, col=1, gridcolor='rgba(255,255,255,0.1)')
fig.update_yaxes(title_text="Дистанция (м)", row=2, col=2, gridcolor='rgba(255,255,255,0.1)')
st.plotly_chart(fig, use_container_width=True)

st.markdown("## Показатели выбранного поезда")
selected = st.selectbox("Выберите поезд", list(range(1, len(all_dfs) + 1)), index=0)
row = state_at_t_smooth(all_dfs[selected - 1], t_cur)
if row is not None:
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Скорость", f"{row['v_км/ч']:.1f} км/ч")
    m2.metric("Режим движения", row['режим'])
    m3.metric("Расстояние до цели", f"{row['расст_до_цели_м']:.0f} м")
    m4.metric("Тормозной путь", f"{row['тормозной_путь_м']:.0f} м")
    m5.metric("Время в нейтрали", f"{row['t_в_нейтрали_с']:.1f} с")

    m6, m7, m8, m9 = st.columns(4)
    m6.metric("Активное ограничение", row['активное_огр'])
    m7.metric("Эффективное ограничение", f"{row['v_огр_эфф_км/ч']:.1f} км/ч")
    m8.metric("Ускорение", f"{row['a_м/с²']:.3f} м/с²")
    m9.metric("Позиция головы", f"{row['s_голова_м'] / 1000:.2f} км")

st.markdown("## Временная шкала событий")
fig_tl = go.Figure()
for tid, df_i in enumerate(all_dfs, 1):
    if df_i.empty:
        continue
    c = TRAIN_COLORS[(tid - 1) % len(TRAIN_COLORS)]
    fig_tl.add_vline(x=df_i['t_абс_с'].iloc[0] / 60, line_color=c,
                     line_dash="dot", annotation_text=f"Старт №{tid}",
                     annotation_position="top", opacity=0.7)
    fig_tl.add_vline(x=df_i['t_абс_с'].iloc[-1] / 60, line_color=c,
                     line_dash="dash", annotation_text=f"Финиш №{tid}",
                     annotation_position="top", opacity=0.7)
    blocks = (df_i['режим'] != df_i['режим'].shift(1)).cumsum()
    for _, g in df_i.groupby(blocks):
        if g['режим'].iloc[0] == 'выбег':
            fig_tl.add_vline(x=g['t_абс_с'].iloc[0] / 60, line_color='#7f7f7f',
                             line_dash="dot", annotation_text=f"Выбег №{tid}",
                             annotation_position="bottom", opacity=0.5)

fig_tl.add_vline(x=t_cur / 60, line_color="yellow", line_width=2)
fig_tl.update_layout(
    height=200,
    xaxis_title="Время (минуты)",
    yaxis=dict(visible=False),
    margin=dict(l=20, r=20, t=40, b=40),
    plot_bgcolor='rgba(10,10,15,1)', paper_bgcolor='rgba(10,10,15,1)',
    font=dict(color='white')
)
fig_tl.update_xaxes(gridcolor='rgba(255,255,255,0.1)')
st.plotly_chart(fig_tl, use_container_width=True)

if st.session_state.get('playing', False):
    step = 2.0 * speed_factor
    st.session_state['t_cur'] = min(t_cur + step, t_max_global)
    time.sleep(0.05)
    st.rerun()
