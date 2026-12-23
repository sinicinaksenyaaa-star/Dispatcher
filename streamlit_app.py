# streamlit_app.py — панель диспетчера (всё в одном файле)
import time

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st


# ============================================================
# ЧАСТЬ 1. Логика симуляции
# ============================================================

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


def simulate_train(train_id, t_start, cfg, leading=None, max_steps=100000):
    a_acc = cfg['a_acc']
    a_brake = cfg['a_brake']
    L_train = cfg['L_train']
    ds = cfg['ds']
    safety_margin = cfg['safety_margin']
    COAST_MIN = cfg['COAST_MIN']
    S_stop = cfg['S_stop']
    speed_limits_ms = cfg['speed_limits_ms']
    MIN_DIST_TO_LEAD = cfg['MIN_DIST_TO_LEAD']

    s_head = 0.0
    s_tail = -L_train
    v = 0.0
    t_abs = float(t_start)
    last_powered = None
    time_in_neutral = 0.0
    results = []
    step = 0

    while step < max_steps:
        if leading is not None and t_abs >= leading.t_max:
            s_stop_eff = min(S_stop, leading.s_t_final - MIN_DIST_TO_LEAD)
        else:
            s_stop_eff = S_stop

        if s_head >= s_stop_eff:
            break

        v_lim_head = get_speed_limit(s_head, speed_limits_ms)
        v_lim_tail = get_speed_limit_for_tail(max(s_tail, 0), speed_limits_ms)
        v_limit_eff = min(v_lim_head, v_lim_tail)

        dist_static, v_tgt_static = find_next_static_restriction(
            s_head, v, speed_limits_ms, s_stop_eff
        )

        dyn_active = False
        active_restriction = 'статическое'
        if leading is not None:
            s_h_lead, s_t_lead, v_lead = leading.at(t_abs)
            D = s_t_lead - s_head
            if D > 0 and v > v_lead:
                dist_dyn = max(D - MIN_DIST_TO_LEAD, 0.0)
                v_tgt_dyn = v_lead
                dyn_active = True
            if D > 0 and D < 3 * MIN_DIST_TO_LEAD:
                v_limit_eff = min(v_limit_eff, v_lead)

        s_brake_static = braking_distance_to_speed(v, v_tgt_static, a_brake)
        if dyn_active:
            s_brake_dyn = braking_distance_to_speed(v, v_tgt_dyn, a_brake)
            slack_static = dist_static - s_brake_static
            slack_dyn = dist_dyn - s_brake_dyn
            if slack_dyn < slack_static:
                dist_to_target, v_target, s_brake_needed = dist_dyn, v_tgt_dyn, s_brake_dyn
                active_restriction = f'поезд №{train_id - 1}'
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
        s_head += ds
        s_tail = s_head - L_train
        v = v_new
        step += 1

    return pd.DataFrame(results)


def run_group(cfg):
    all_dfs = []
    leading_traj = None
    for train_id in range(1, cfg['N_TRAINS'] + 1):
        t_start = (train_id - 1) * cfg['HEADWAY_SEC']
        df_i = simulate_train(train_id, t_start, cfg, leading=leading_traj)
        all_dfs.append(df_i)
        leading_traj = LeadingTrajectory(df_i)
    df_all = pd.concat(all_dfs, ignore_index=True) if all_dfs else pd.DataFrame()
    return all_dfs, df_all


# ============================================================
# ЧАСТЬ 2. Панель Streamlit
# ============================================================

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

N_TRAINS = st.sidebar.slider("Поездов в группе", 1, 8, 3)
HEADWAY_SEC = st.sidebar.number_input("Интервал отправления, с", 60, 3600, 600, 30)
MIN_DIST_TO_LEAD = st.sidebar.number_input("Мин. дистанция, м", 100, 5000, 800, 50)
COAST_MIN = st.sidebar.number_input("Мин. выбег, с", 0, 120, 45, 5)

with st.sidebar.expander("Дополнительно"):
    a_acc = st.number_input("Ускорение, м/с²", 0.005, 0.5, 0.03, 0.005, format="%.3f")
    a_brake = st.number_input("Торможение, м/с²", -0.5, -0.01, -0.1, 0.01, format="%.3f")
    L_train = st.number_input("Длина поезда, м", 100, 3000, 1000, 50)
    ds = st.number_input("Шаг по пути, м", 10, 200, 50, 10)
    safety_margin = st.number_input("Запас к тормозному пути, м", 0, 1000, 100, 10)
    S_stop = st.number_input("Конец маршрута, м", 1000, 100000, 30000, 500)

st.sidebar.subheader("Ограничения скорости")
default_limits = pd.DataFrame(
    [(0, 5000, 80), (5000, 8000, 40), (8000, 18000, 80),
     (18000, 22000, 60), (22000, 30000, 80)],
    columns=["s_начало, м", "s_конец, м", "V_max, км/ч"]
)
limits_df = st.sidebar.data_editor(
    default_limits, num_rows="dynamic",
    key="limits_editor", use_container_width=True
)

speed_limits_kmh = [
    (int(r["s_начало, м"]), int(r["s_конец, м"]), float(r["V_max, км/ч"]))
    for _, r in limits_df.iterrows()
]
speed_limits_ms = [(s1, s2, v / 3.6) for s1, s2, v in speed_limits_kmh]

cfg = {
    'a_acc': a_acc, 'a_brake': a_brake, 'L_train': L_train, 'ds': ds,
    'safety_margin': safety_margin, 'COAST_MIN': COAST_MIN, 'S_stop': S_stop,
    'speed_limits_ms': speed_limits_ms, 'MIN_DIST_TO_LEAD': MIN_DIST_TO_LEAD,
    'N_TRAINS': N_TRAINS, 'HEADWAY_SEC': HEADWAY_SEC,
}

cfg_hash = hash(str(sorted(cfg.items())) + str(speed_limits_kmh))
if st.session_state.get('cfg_hash') != cfg_hash or 'all_dfs' not in st.session_state:
    with st.spinner("Считаем прогон..."):
        all_dfs, df_all = run_group(cfg)
    st.session_state['all_dfs'] = all_dfs
    st.session_state['df_all'] = df_all
    st.session_state['cfg_hash'] = cfg_hash
    st.session_state['t_cur'] = 0.0

all_dfs = st.session_state['all_dfs']
df_all = st.session_state['df_all']

if df_all.empty:
    st.warning("Прогон пуст — проверьте параметры.")
    st.stop()

t_max_global = float(df_all['t_абс_с'].max())

st.markdown("### Воспроизведение")
c1, c2, c3, c4 = st.columns([1, 1, 2, 2])
if c1.button("⏸ / ▶"):
    st.session_state['playing'] = not st.session_state.get('playing', False)
speed_factor = c2.selectbox("Скорость", [1, 5, 20, 60, 200], index=2)
t_cur = c3.slider("Момент времени, с", 0.0, t_max_global,
                  st.session_state.get('t_cur', 0.0), 10.0)
st.session_state['t_cur'] = t_cur
c4.metric("Текущее время, мин", f"{t_cur / 60:.1f}")

st.markdown("### Схема маршрута")


def state_at_t(df_i, t):
    if df_i.empty:
        return None
    idx = (df_i['t_абс_с'] - t).abs().idxmin()
    return df_i.loc[idx]


fig_track = go.Figure()
for s1, s2, v in speed_limits_kmh:
    color = 'rgba(255,0,0,0.08)' if v < 80 else 'rgba(0,0,255,0.05)'
    fig_track.add_vrect(x0=s1 / 1000, x1=s2 / 1000, fillcolor=color, line_width=0,
                        annotation_text=f"{v:.0f}", annotation_position="top")

for tid, df_i in enumerate(all_dfs, 1):
    row = state_at_t(df_i, t_cur)
    if row is None:
        continue
    s_h = row['s_голова_м'] / 1000
    s_t = row['s_хвост_м'] / 1000
    color = MODE_COLORS.get(row['режим'], 'gray')
    fig_track.add_shape(type="rect", x0=s_t, x1=s_h, y0=0.4, y1=0.6,
                        fillcolor=color, line=dict(color='black', width=1))
    fig_track.add_annotation(x=(s_h + s_t) / 2, y=0.5,
                             text=f"№{tid} {row['v_км/ч']:.0f}",
                             showarrow=False, font=dict(color='white', size=11))
    if tid > 1:
        fig_track.add_shape(type="rect", x0=s_t - MIN_DIST_TO_LEAD / 1000, x1=s_t,
                            y0=0.3, y1=0.7, fillcolor='rgba(255,0,0,0.10)',
                            line=dict(width=0))

fig_track.update_layout(height=220, xaxis_title="Путь, км",
                        yaxis=dict(visible=False, range=[0, 1]),
                        showlegend=False, margin=dict(l=10, r=10, t=30, b=40))
st.plotly_chart(fig_track, use_container_width=True)

st.markdown("### Графики (накоплено до текущего момента)")
df_upto = df_all[df_all['t_абс_с'] <= t_cur]

fig = make_subplots(rows=2, cols=2,
                    subplot_titles=("V(S) — скорость по пути", "V(t) — скорость по времени",
                                    "S(t) — путь-время", "Дистанция между поездами"))

for tid, df_i in enumerate(all_dfs, 1):
    d = df_upto[df_upto['поезд'] == tid]
    if d.empty:
        continue
    fig.add_trace(go.Scatter(x=d['s_голова_м'] / 1000, y=d['v_км/ч'],
                             mode='lines', name=f"№{tid}",
                             line=dict(color=TRAIN_COLORS[(tid - 1) % len(TRAIN_COLORS)])),
                  row=1, col=1)
    fig.add_trace(go.Scatter(x=d['t_абс_с'] / 60, y=d['v_км/ч'],
                             mode='lines', name=f"№{tid}",
                             line=dict(color=TRAIN_COLORS[(tid - 1) % len(TRAIN_COLORS)]),
                             showlegend=False),
                  row=1, col=2)
    fig.add_trace(go.Scatter(x=d['t_абс_с'] / 60, y=d['s_голова_м'] / 1000,
                             mode='lines', name=f"№{tid} голова",
                             line=dict(color=TRAIN_COLORS[(tid - 1) % len(TRAIN_COLORS)]),
                             showlegend=False),
                  row=2, col=1)
    fig.add_trace(go.Scatter(x=d['t_абс_с'] / 60, y=d['s_хвост_м'] / 1000,
                             mode='lines', name=f"№{tid} хвост",
                             line=dict(color=TRAIN_COLORS[(tid - 1) % len(TRAIN_COLORS)], dash='dot'),
                             showlegend=False),
                  row=2, col=1)

for i in range(1, len(all_dfs)):
    df_lead = all_dfs[i - 1]
    df_foll = all_dfs[i]
    if df_lead.empty or df_foll.empty:
        continue
    lt = LeadingTrajectory(df_lead)
    d_f = df_foll[df_foll['t_абс_с'] <= t_cur]
    if d_f.empty:
        continue
    dist = [lt.at(t)[1] - s for t, s in zip(d_f['t_абс_с'], d_f['s_голова_м'])]
    fig.add_trace(go.Scatter(x=d_f['t_абс_с'] / 60, y=dist,
                             mode='lines', name=f"{i + 1}←{i}",
                             line=dict(color=TRAIN_COLORS[i % len(TRAIN_COLORS)]),
                             showlegend=False),
                  row=2, col=2)

fig.add_hline(y=MIN_DIST_TO_LEAD, line_dash="dash", line_color="red",
              row=2, col=2, annotation_text=f"MIN {MIN_DIST_TO_LEAD} м")

fig.update_layout(height=700, margin=dict(l=10, r=10, t=40, b=20))
fig.update_xaxes(title_text="Путь, км", row=1, col=1)
fig.update_xaxes(title_text="Время, мин", row=1, col=2)
fig.update_xaxes(title_text="Время, мин", row=2, col=1)
fig.update_xaxes(title_text="Время, мин", row=2, col=2)
fig.update_yaxes(title_text="v, км/ч", row=1, col=1)
fig.update_yaxes(title_text="v, км/ч", row=1, col=2)
fig.update_yaxes(title_text="Путь, км", row=2, col=1)
fig.update_yaxes(title_text="Дистанция, м", row=2, col=2)
st.plotly_chart(fig, use_container_width=True)

st.markdown("### Состояние выбранного поезда")
selected = st.selectbox("Поезд", list(range(1, len(all_dfs) + 1)), index=0)
row = state_at_t(all_dfs[selected - 1], t_cur)
if row is not None:
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Скорость, км/ч", f"{row['v_км/ч']:.1f}")
    m2.metric("Режим", row['режим'])
    m3.metric("До цели, м", f"{row['расст_до_цели_м']:.0f}")
    m4.metric("Тормозной путь, м", f"{row['тормозной_путь_м']:.0f}")
    m5, m6, m7 = st.columns(3)
    m5.metric("Активное ограничение", row['активное_огр'])
    m6.metric("v огр эфф, км/ч", f"{row['v_огр_эфф_км/ч']:.1f}")
    m7.metric("t в нейтрали, с", f"{row['t_в_нейтрали_с']:.1f}")

st.markdown("### Временная шкала событий")
fig_tl = go.Figure()
for tid, df_i in enumerate(all_dfs, 1):
    if df_i.empty:
        continue
    c = TRAIN_COLORS[(tid - 1) % len(TRAIN_COLORS)]
    fig_tl.add_vline(x=df_i['t_абс_с'].iloc[0] / 60, line_color=c,
                     line_dash="dot", annotation_text=f"Старт №{tid}",
                     annotation_position="top", opacity=0.6)
    fig_tl.add_vline(x=df_i['t_абс_с'].iloc[-1] / 60, line_color=c,
                     line_dash="dot", annotation_text=f"Финиш №{tid}",
                     annotation_position="top", opacity=0.6)
    blocks = (df_i['режим'] != df_i['режим'].shift(1)).cumsum()
    for _, g in df_i.groupby(blocks):
        if g['режим'].iloc[0] == 'выбег':
            fig_tl.add_vline(x=g['t_абс_с'].iloc[0] / 60, line_color='#7f7f7f',
                             line_dash="dot", annotation_text=f"Выбег №{tid}",
                             annotation_position="bottom", opacity=0.5)

fig_tl.add_vline(x=t_cur / 60, line_color="black", line_width=2)
fig_tl.update_layout(height=180, xaxis_title="Время, мин",
                     yaxis=dict(visible=False),
                     margin=dict(l=10, r=10, t=30, b=40))
st.plotly_chart(fig_tl, use_container_width=True)

if st.session_state.get('playing', False):
    step = 10.0 * speed_factor
    st.session_state['t_cur'] = min(t_cur + step, t_max_global)
    time.sleep(0.05)
    st.rerun()
