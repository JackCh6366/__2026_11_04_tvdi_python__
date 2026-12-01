import streamlit as st

st.set_page_config(
    page_title="冒險者公會｜英雄總覽",
    page_icon="⚔️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Noto+Sans+TC:wght@400;500;600;700;800&display=swap');

    :root {
        --ink: #223047;
        --muted: #78869a;
        --line: rgba(52, 72, 98, .11);
        --surface: rgba(255, 255, 255, .9);
        --teal: #168f7a;
        --gold: #a96d14;
    }

    .stApp {
        background:
            radial-gradient(ellipse at 12% 0%, rgba(117, 220, 199, .2), transparent 34%),
            radial-gradient(ellipse at 93% 8%, rgba(246, 208, 146, .24), transparent 30%),
            #f5f7fb;
        color: var(--ink);
        font-family: 'DM Sans', 'Noto Sans TC', sans-serif;
        color-scheme: light;
    }
    .block-container { max-width: 1240px; padding: 3rem 2rem 4rem; }
    [data-testid="stHeader"] { background: transparent; }
    h1, h2, h3, p { font-family: 'DM Sans', 'Noto Sans TC', sans-serif; }
    .hero-header {
        display: flex; justify-content: space-between; align-items: flex-start;
        gap: 24px; margin-bottom: 30px;
    }
    .eyebrow {
        color: var(--teal); font-size: 12px; font-weight: 700;
        letter-spacing: .16em; text-transform: uppercase; margin-bottom: 12px;
    }
    .hero-header h1 {
        color: var(--ink); font-size: clamp(30px, 4vw, 42px);
        font-weight: 800; letter-spacing: -.04em; margin: 0 0 8px;
    }
    .hero-header p { color: var(--muted); font-size: 15px; margin: 0; }
    .demo-badge {
        white-space: nowrap; border: 1px solid rgba(22, 143, 122, .2);
        background: rgba(22, 143, 122, .07); color: var(--teal);
        border-radius: 999px; padding: 9px 14px; font-size: 12px; font-weight: 700;
        margin-top: 8px;
    }
    .metric-card, .hero-card, .battle-card, .activity-card {
        background: var(--surface); border: 1px solid var(--line);
        border-radius: 18px; box-shadow: 0 12px 34px rgba(37, 54, 75, .07);
    }
    .metric-card { padding: 19px 20px; min-height: 112px; }
    .metric-label { color: var(--muted); font-size: 12px; font-weight: 600; }
    .metric-value { color: var(--ink); font-size: 27px; font-weight: 700; margin-top: 9px; }
    .metric-note { color: var(--teal); font-size: 11px; margin-top: 2px; }
    .section-heading {
        display: flex; justify-content: space-between; align-items: end;
        margin: 34px 0 15px;
    }
    .section-heading h2 { color: var(--ink); font-size: 19px; margin: 0; font-weight: 700; }
    .section-heading span { color: var(--muted); font-size: 12px; }
    .hero-card { padding: 22px; min-height: 236px; }
    .hero-top { display: flex; align-items: center; gap: 15px; }
    .avatar {
        width: 54px; height: 54px; display: grid; place-items: center;
        border-radius: 16px; font-size: 27px;
    }
    .avatar-warrior { background: linear-gradient(145deg, #fff0d6, #f8dfc7); }
    .avatar-mage { background: linear-gradient(145deg, #e1edff, #ece5ff); }
    .hero-name { color: var(--ink); font-size: 17px; font-weight: 700; }
    .hero-class { color: var(--muted); font-size: 12px; margin-top: 3px; }
    .level {
        margin-left: auto; color: var(--gold); border: 1px solid rgba(169, 109, 20, .17);
        background: rgba(242, 200, 121, .16); border-radius: 8px;
        padding: 5px 8px; font-size: 11px; font-weight: 700;
    }
    .bar-label { display: flex; justify-content: space-between; color: var(--muted); font-size: 11px; margin: 20px 0 7px; }
    .bar-track { height: 7px; background: rgba(34,48,71,.09); border-radius: 99px; overflow: hidden; }
    .bar-fill { height: 100%; border-radius: 99px; background: linear-gradient(90deg, #168f7a, #70cdb3); }
    .hero-stats { display: flex; gap: 22px; margin-top: 17px; }
    .hero-stat { color: var(--muted); font-size: 11px; }
    .hero-stat strong { color: var(--ink); font-size: 14px; margin-left: 5px; }
    .battle-card { padding: 22px 24px; }
    .battle-info { color: var(--muted); font-size: 13px; margin: 5px 0 18px; }
    .enemy-row { display: flex; justify-content: space-between; color: var(--ink); font-size: 13px; margin-bottom: 8px; }
    .enemy-row span:last-child { color: var(--muted); }
    .enemy-fill { background: linear-gradient(90deg, #d66b65, #f1a16e); }
    .activity-card { padding: 4px 20px; }
    .activity-row {
        display: flex; align-items: center; gap: 12px;
        padding: 14px 0; border-bottom: 1px solid var(--line);
        color: var(--ink); font-size: 13px;
    }
    .activity-row:last-child { border-bottom: 0; }
    .activity-icon {
        width: 30px; height: 30px; display: grid; place-items: center;
        border-radius: 10px; background: rgba(34,48,71,.06);
    }
    .activity-time { color: var(--muted); font-size: 11px; margin-left: auto; }
    .stButton > button {
        border-radius: 10px; border: 1px solid rgba(22, 143, 122, .28);
        background: linear-gradient(135deg, #2bb59a, #168f7a);
        color: #fff; font-weight: 700; padding: 9px 17px;
    }
    .stButton > button:hover { border-color: var(--teal); color: #fff; filter: brightness(1.05); }
    .stButton > button:focus { box-shadow: 0 0 0 2px rgba(22, 143, 122, .2); }
    @media (max-width: 700px) {
        .block-container { padding: 2rem 1rem 3rem; }
        .hero-header { flex-direction: column; gap: 12px; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="hero-header">
      <div>
        <div class="eyebrow">ADVENTURERS GUILD · DASHBOARD</div>
        <h1>英雄總覽</h1>
        <p>整裝待發，下一場冒險即將開始。</p>
      </div>
      <div class="demo-badge">✦ 展示模式・範例資料</div>
    </div>
    """,
    unsafe_allow_html=True,
)

metrics = st.columns(4)
for column, label, value, note in zip(
    metrics,
    ("隊伍成員", "今日任務", "累積戰力", "公會評級"),
    ("02", "03", "2,840", "A"),
    ("全員狀態良好", "1 項進行中", "較上週 +12%", "新銳冒險者"),
):
    with column:
        st.markdown(
            f"""
            <div class="metric-card">
              <div class="metric-label">{label}</div>
              <div class="metric-value">{value}</div>
              <div class="metric-note">↗ {note}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

st.markdown(
    '<div class="section-heading"><h2>冒險小隊</h2><span>本日狀態 · 09:41 更新</span></div>',
    unsafe_allow_html=True,
)

heroes = st.columns(2, gap="medium")
with heroes[0]:
    st.markdown(
        """
        <div class="hero-card">
          <div class="hero-top">
            <div class="avatar avatar-warrior">🛡️</div>
            <div><div class="hero-name">亞瑟</div><div class="hero-class">聖殿騎士 · 前線守護</div></div>
            <div class="level">LV. 24</div>
          </div>
          <div class="bar-label"><span>生命值 HP</span><span>120 / 140</span></div>
          <div class="bar-track"><div class="bar-fill" style="width:86%"></div></div>
          <div class="hero-stats"><div class="hero-stat">⚔️ 攻擊<strong>25</strong></div><div class="hero-stat">✦ 防禦<strong>18</strong></div><div class="hero-stat">◇ 經驗<strong>72%</strong></div></div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with heroes[1]:
    st.markdown(
        """
        <div class="hero-card">
          <div class="hero-top">
            <div class="avatar avatar-mage">🔮</div>
            <div><div class="hero-name">莉亞</div><div class="hero-class">星辰術士 · 遠程支援</div></div>
            <div class="level">LV. 21</div>
          </div>
          <div class="bar-label"><span>魔力值 MP</span><span>88 / 100</span></div>
          <div class="bar-track"><div class="bar-fill" style="width:88%"></div></div>
          <div class="hero-stats"><div class="hero-stat">✧ 魔攻<strong>32</strong></div><div class="hero-stat">◈ 速度<strong>21</strong></div><div class="hero-stat">◇ 經驗<strong>46%</strong></div></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown(
    '<div class="section-heading"><h2>訓練場</h2><span>互動示範 · 不會儲存資料</span></div>',
    unsafe_allow_html=True,
)

if "practice3_slime_hp" not in st.session_state:
    st.session_state.practice3_slime_hp = 40

with st.container():
    st.markdown(
        """
        <div class="battle-card">
          <div style="color:var(--ink);font-size:16px;font-weight:700">⚔️ 木樁訓練：史萊姆</div>
          <div class="battle-info">亞瑟正在訓練場進行攻擊演練，試著發動一次攻擊。</div>
        """,
        unsafe_allow_html=True,
    )
    hp = st.session_state.practice3_slime_hp
    percent = hp / 40 * 100
    st.markdown(
        f"""
        <div class="enemy-row"><span>🟢 史萊姆　生命值</span><span>{hp} / 40 HP</span></div>
        <div class="bar-track"><div class="bar-fill enemy-fill" style="width:{percent}%"></div></div>
        """,
        unsafe_allow_html=True,
    )
    action, reset, _ = st.columns([1.2, 1, 5])
    with action:
        attack_clicked = st.button("⚔️ 發動攻擊", key="practice3_attack")
    with reset:
        reset_clicked = st.button("重新開始", key="practice3_reset")
    if attack_clicked:
        st.session_state.practice3_slime_hp = max(0, hp - 12)
        if st.session_state.practice3_slime_hp == 0:
            st.success("訓練完成！史萊姆已被擊敗。")
        else:
            st.info("命中！造成 12 點傷害。")
    if reset_clicked:
        st.session_state.practice3_slime_hp = 40
        st.rerun()
    st.markdown("</div>", unsafe_allow_html=True)

st.markdown(
    '<div class="section-heading"><h2>冒險紀錄</h2><span>最近活動</span></div>',
    unsafe_allow_html=True,
)
st.markdown(
    """
    <div class="activity-card">
      <div class="activity-row"><div class="activity-icon">🏆</div><span>完成「迷霧森林巡查」任務</span><span class="activity-time">今天 09:20</span></div>
      <div class="activity-row"><div class="activity-icon">⬆️</div><span>莉亞升至 21 級</span><span class="activity-time">昨天 17:45</span></div>
      <div class="activity-row"><div class="activity-icon">🎁</div><span>領取每日登入獎勵 · 金幣 ×120</span><span class="activity-time">昨天 09:00</span></div>
    </div>
    """,
    unsafe_allow_html=True,
)
