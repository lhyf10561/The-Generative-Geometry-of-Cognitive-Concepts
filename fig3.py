import numpy as np
import matplotlib.pyplot as plt

# ==================== 1. 基础参数与网络设置 ====================
N = 10
# 标准拓扑结构 W
W = np.array([
    [  0.000,  -0.183,   0.000,   0.000,  -0.186,   0.000,   0.000,   0.108,   0.107,   0.000],
    [ -0.180,   0.000,  -0.216,   0.000,  -0.186,   0.000,   0.108,   0.000,   0.000,   0.000],
    [  0.000,  -0.214,   0.000,  -0.183,   0.000,   0.000,   0.000,   0.000,   0.000,   0.000],
    [  0.000,   0.000,  -0.217,   0.000,  -0.186,   0.000,   0.000,   0.000,   0.000,   0.000],
    [ -0.185,  -0.214,   0.000,  -0.218,   0.000,   0.000,   0.000,   0.000,   0.000,   0.091],
    [  0.000,   0.000,   0.000,   0.000,   0.000,   0.000,  -0.217,   0.000,   0.000,  -0.183],
    [  0.000,   0.106,   0.000,   0.000,   0.000,  -0.220,   0.000,  -0.189,   0.000,  -0.190],
    [  0.107,   0.000,   0.000,   0.000,   0.000,   0.000,  -0.211,   0.000,  -0.214,   0.000],
    [  0.092,   0.000,   0.000,   0.000,   0.000,   0.000,   0.000,  -0.215,   0.000,  -0.184],
    [  0.000,   0.000,   0.000,   0.000,   0.093,  -0.183,  -0.213,   0.000,  -0.215,   0.000]
])

nodes_A = [0, 1, 2, 3, 4]
nodes_B = [5, 6, 7, 8, 9]

# 初始资源设定
# Part A (相变): 红军微弱优势，用于测试稳态
X0_A = np.array([10, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 11.0, 12.0, 15])

# Part B (动态): 完全中立，用于测试学习速度差异
X0_B = np.ones(N) * 10.0

# 共享物理内核
def get_physics_derivative(X, W):
    X = np.maximum(X, 0)
    dXdt = np.zeros(N)
    S = np.maximum(0, -W)
    P = np.maximum(0, W)
    sharing_outflow = X * np.sum(S, axis=1)
    sharing_inflow = S.T @ X
    dXdt += sharing_inflow - sharing_outflow
    for j in range(N):
        plunderers = np.where(P[:, j] > 0)[0]
        if len(plunderers) > 0:
            total_demand = np.sum(P[plunderers, j] * X[plunderers])
            if total_demand > 0:
                max_rate = X[j] / 0.01
                actual_rate = min(total_demand, max_rate)
                dXdt[j] -= actual_rate
                for i_p in plunderers:
                    share = P[i_p, j] * X[i_p] / total_demand
                    dXdt[i_p] += share * actual_rate
    return dXdt

# ==================== 2. 仿真引擎 ====================

# 引擎 A: 固定温度 (用于相变图)
def run_fixed_temp(rate, X0, t_end=100, dt=0.01):
    steps = int(t_end / dt)
    t_hist = np.linspace(0, t_end, steps)
    X_hist = np.zeros((steps, N))
    X_curr = X0.copy()
    X_hist[0] = X_curr
    np.random.seed(42) # 固定随机性
    
    for i in range(1, steps):
        dX_phys = get_physics_derivative(X_curr, W) * dt
        # 热力学抽取
        extraction = X_curr * rate * dt
        pool = np.sum(extraction)
        # 随机重分配 (使用 Dirichlet 增加方差)
        weights = np.random.dirichlet(np.ones(N) * 0.1)
        dX_therm = (pool * weights) - extraction
        
        X_curr = np.maximum(X_curr + dX_phys + dX_therm, 0)
        X_hist[i] = X_curr
    return t_hist, X_hist

# 引擎 B: 动态降温 (用于证据积累)
def run_dynamic_learning(X0, speed_A, speed_B, t_end=200, dt=0.01):
    steps = int(t_end / dt)
    t_hist = np.linspace(0, t_end, steps)
    X_hist = np.zeros((steps, N))
    X_curr = X0.copy()
    X_hist[0] = X_curr
    np.random.seed(42)
    start_rate = 0.5
    
    for i in range(1, steps):
        t = t_hist[i]
        # 计算当前的确认度 (Confidence)
        conf_A = min(t * speed_A, 1.0)
        conf_B = min(t * speed_B, 1.0)
        
        # 转换为抽取率 (Rate)
        rate_A = start_rate * (1.0 - conf_A)
        rate_B = start_rate * (1.0 - conf_B)
        
        current_rates = np.zeros(N)
        # 加一点点个体差异噪声
        noise = (np.random.rand(N) - 0.5) * 0.02
        current_rates[nodes_A] = np.maximum(rate_A + noise[nodes_A], 0)
        current_rates[nodes_B] = np.maximum(rate_B + noise[nodes_B], 0)
        
        dX_phys = get_physics_derivative(X_curr, W) * dt
        
        extraction = X_curr * current_rates * dt
        pool = np.sum(extraction)
        weights = np.random.dirichlet(np.ones(N) * 0.1)
        dX_therm = (pool * weights) - extraction
        
        X_curr = np.maximum(X_curr + dX_phys + dX_therm, 0)
        X_hist[i] = X_curr
    return t_hist, X_hist

# ==================== 3. 运行计算 ====================
print("1. 计算相变曲线 (Part A)...")
# 关键步骤：把要标注的典型温度点插入扫描列表，确保黑圈在折线上
target_temps = [0.05, 0.15, 0.50]
rates_scan = np.unique(np.concatenate([np.linspace(0.0, 0.6, 25), target_temps]))
rates_scan.sort()

orders = []
for rate in rates_scan:
    _, X_h = run_fixed_temp(rate, X0_A, t_end=100)
    # 取最后 2000 步平均值
    last_win = X_h[-2000:]
    avg = np.mean(last_win, axis=0)
    ord_param = abs(np.sum(avg[nodes_A]) - np.sum(avg[nodes_B])) / np.sum(avg)
    orders.append(ord_param)

print("2. 计算典型状态时序 (Part A)...")
# 使用同样的三个温度点
t_low, X_low = run_fixed_temp(target_temps[0], X0_A)
t_crit, X_crit = run_fixed_temp(target_temps[1], X0_A)
t_high, X_high = run_fixed_temp(target_temps[2], X0_A)

print("3. 计算动态学习过程 (Part B)...")
# 场景1：红快 (0.02 vs 0.01)
t_red, X_red = run_dynamic_learning(X0_B, 0.02, 0.01)
# 场景2：蓝快 (0.01 vs 0.02)
t_blue, X_blue = run_dynamic_learning(X0_B, 0.01, 0.02)

# ==================== 4. 绘图代码 ====================
fig = plt.figure(figsize=(20, 14))
# 布局设计
gs = fig.add_gridspec(2, 2, height_ratios=[1.2, 1], width_ratios=[1, 1])
gs_right_col = gs[0, 1].subgridspec(3, 1, hspace=0.4) # 右上角分为3行

# --- 统一纵轴范围 ---
# 计算 Part A 的总资源 (用于右上图)
total_res_A = np.sum(X0_A)
ylim_A = total_res_A * 1.1

# 计算 Part B 的总资源 (用于下图)
total_res_B = np.sum(X0_B)
ylim_B = total_res_B * 1.1

# --- (a) 左上：相变图 ---
ax_ph = fig.add_subplot(gs[0, 0])
col_ph = '#d62728'
ax_ph.plot(rates_scan, orders, 'o-', color=col_ph, lw=3, ms=8)
ax_ph.set_xlabel('Fixed Drainage Ratio (Temperature T)', fontsize=14)
ax_ph.set_ylabel('Order Parameter (Win Margin)', fontsize=14, color=col_ph)
ax_ph.tick_params(axis='y', labelcolor=col_ph)
ax_ph.set_title('(a) Thermodynamic Phase Diagram', fontsize=16, fontweight='bold', loc='left')
ax_ph.grid(True, alpha=0.3)
ax_ph.set_ylim(-0.05, 1.05)

# 背景色块
ax_ph.axvspan(0, 0.15, color='#ff9999', alpha=0.15)
ax_ph.text(0.02, 0.2, "Solid Phase\n(Decided)", color='#8b0000', fontweight='bold')
ax_ph.axvspan(0.35, 0.6, color='#9999ff', alpha=0.15)
ax_ph.text(0.45, 0.2, "Liquid Phase\n(Undecided)", color='#00008b', fontweight='bold')

# 标注三个点
labels = ['Low T', 'Critical', 'High T']
offsets = [(0.02, 0.0), (0.02, 0.0), (0.0, 0.05)] # x, y 偏移
aligns = [('left', 'center'), ('left', 'center'), ('center', 'bottom')]

for r, lbl, off, alg in zip(target_temps, labels, offsets, aligns):
    # 找到精确对应的索引
    idx = np.where(np.isclose(rates_scan, r))[0][0]
    val = orders[idx]
    ax_ph.plot(r, val, 'ko', ms=12, mfc='none', mew=2)
    ax_ph.text(r+off[0], val+off[1], lbl, fontsize=12, ha=alg[0], va=alg[1])

# --- (b) 右上：典型状态时序 ---
states_data = [(t_low, X_low, '(b1) Low T (0.05): Solid WTA'),
               (t_crit, X_crit, '(b2) Critical (0.20): Noisy WTA'),
               (t_high, X_high, '(b3) High T (0.50): Liquid Oscillation')]

for i, (t_d, X_d, title) in enumerate(states_data):
    ax = fig.add_subplot(gs_right_col[i])
    ax.plot(t_d, np.sum(X_d[:, nodes_A], axis=1), 'r-', label='Faction A')
    ax.plot(t_d, np.sum(X_d[:, nodes_B], axis=1), 'b-', label='Faction B')
    ax.set_title(title, fontsize=12, fontweight='bold', loc='left')
    ax.set_ylim(0, ylim_A) # 统一纵轴
    ax.grid(True, alpha=0.3)
    if i == 0: ax.legend(loc='right', fontsize=10)
    if i < 2: ax.set_xticklabels([]) # 隐藏前两个的x轴标签
    if i == 2: ax.set_xlabel('Time Steps', fontsize=12)

# --- (c) 下排：动态证据积累 ---
# c1: 红快
ax_c1 = fig.add_subplot(gs[1, 0])
ax_c1.plot(t_red, np.sum(X_red[:, nodes_A], axis=1), 'r-', lw=3, label='Faction A (Fast)')
ax_c1.plot(t_red, np.sum(X_red[:, nodes_B], axis=1), 'b-', lw=3, label='Faction B (Slow)')
ax_c1.set_title('(c1) Red Accumulates Evidence Faster', fontsize=14, fontweight='bold', loc='left')
ax_c1.set_xlabel("Time (Cooling Process)", fontsize=12)
ax_c1.set_ylabel("Total Resource", fontsize=12)
ax_c1.set_ylim(0, ylim_B) # 统一纵轴
ax_c1.grid(True, alpha=0.3)
ax_c1.legend(loc='center right')
# 垂直线
ax_c1.axvline(x=50, color='r', ls='--', alpha=0.5)
ax_c1.text(52, ylim_B*0.8, "Red Confident", color='r', fontweight='bold')

# c2: 蓝快
ax_c2 = fig.add_subplot(gs[1, 1])
ax_c2.plot(t_blue, np.sum(X_blue[:, nodes_A], axis=1), 'r-', lw=3, label='Faction A (Slow)')
ax_c2.plot(t_blue, np.sum(X_blue[:, nodes_B], axis=1), 'b-', lw=3, label='Faction B (Fast)')
ax_c2.set_title('(c2) Blue Accumulates Evidence Faster', fontsize=14, fontweight='bold', loc='left')
ax_c2.set_xlabel("Time (Cooling Process)", fontsize=12)
ax_c2.set_ylim(0, ylim_B) # 统一纵轴
ax_c2.grid(True, alpha=0.3)
ax_c2.legend(loc='center right')
# 垂直线
ax_c2.axvline(x=50, color='b', ls='--', alpha=0.5)
ax_c2.text(52, ylim_B*0.8, "Blue Confident", color='b', fontweight='bold')

plt.tight_layout()
plt.savefig('Final_Combined_Figure.png', dpi=200, bbox_inches='tight')
print("绘图完成！")
plt.show()