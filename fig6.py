import numpy as np
import matplotlib.pyplot as plt
import networkx as nx
from scipy.integrate import solve_ivp
from matplotlib.patches import FancyArrowPatch
from matplotlib.lines import Line2D
import itertools

# ==================== 1. 基础定义 ====================
nodes_original = ['Red', 'Ylw', 'Long', 'Rnd', 'Swt', 'Sour']
nodes_extended = ['Red', 'Ylw', 'Long', 'Rnd', 'Swt', 'Sour', 'G_Lem']
N_orig = 6
N_ext = 7

# 视觉配置
node_colors = ['#ff9999', '#ffff99', '#99ff99', '#ccffcc', '#ffcc99', '#ffffcc', '#ffd700']
line_colors = ['#d62728', '#e6b800', '#2ca02c', '#3cb371', '#ff7f0e', '#bcbd22', '#d4af37']

patterns = {
    'Apple':  np.array([1, 0, 0, 1, 1, 0]), 
    'Banana': np.array([0, 1, 1, 0, 1, 0]), 
    'Lemon':  np.array([0, 1, 0, 1, 0, 1]), 
}

# ==================== 2. 获取权重 (含祖母细胞) ====================
def get_grandmother_network(alpha=0.12, max_epochs=800):
    # A. 基础 6x6
    W_base = np.zeros((N_orig, N_orig))
    P_estimate = np.zeros((N_orig, N_orig))
    np.random.seed(42)
    
    for epoch in range(max_epochs):
        name = np.random.choice(list(patterns.keys()))
        pattern = patterns[name]
        X_input = pattern * 10.0 + np.random.normal(0, 0.2, N_orig)
        
        lr = 0.05
        active_indices = np.where(X_input > 5.0)[0]
        for i in active_indices:
            for j in range(N_orig):
                if i == j: continue
                target = 1.0 if X_input[j] > 5.0 else 0.0
                P_estimate[i, j] += lr * (target - P_estimate[i, j])
    
    observation_count = np.array([260]*6) 
    tau = 80
    confidence = 1.0 - np.exp(-observation_count / tau)
    
    prob_threshold = 0.2
    for i in range(N_orig):
        for j in range(N_orig):
            if i == j: continue
            p = P_estimate[i, j]
            c = confidence[i]
            if p > prob_threshold:
                W_base[i, j] = -alpha * p * c * 0.8 
            else:
                W_base[i, j] = alpha * (1.0 - p) * 1.2 * c 

    # B. 植入祖母细胞
    W_final = np.zeros((N_ext, N_ext))
    W_final[:N_orig, :N_orig] = W_base
    
    idx_red, idx_ylw, idx_long, idx_rnd = 0, 1, 2, 3
    idx_swt, idx_sour, idx_g = 4, 5, 6
    
    w_share = -0.10   
    w_plunder = 0.15  
    
    # 1. 强激活 [黄, 圆, 酸]
    for feat in [idx_ylw, idx_rnd, idx_sour]:
        W_final[idx_g, feat] = w_share 
        W_final[feat, idx_g] = w_share 
        
    # 2. 强互斥 [红, 长]
    for feat in [idx_red, idx_long]:
        W_final[idx_g, feat] = w_plunder
        W_final[feat, idx_g] = w_plunder
        
    # 3. 单向否决 甜 (G 掠夺 Sweet)
    W_final[idx_g, idx_swt] = w_plunder
    
    return W_final

# ==================== 3. 动力学模型 ====================
def dynamics(t, X, W):
    X = np.maximum(X, 0)
    dXdt = np.zeros(len(X))
    S = np.maximum(0, -W)
    P = np.maximum(0, W)
    
    sharing_inflow = S.T @ X
    sharing_outflow = X * np.sum(S, axis=1)
    dXdt += sharing_inflow - sharing_outflow
    
    for j in range(len(X)):
        plunderers = np.where(P[:, j] > 0)[0]
        if len(plunderers) > 0:
            demand = np.sum(P[plunderers, j] * X[plunderers])
            if demand > 0:
                actual = min(demand, X[j]/0.01)
                dXdt[j] -= actual
                for i in plunderers:
                    share = P[i, j] * X[i] / demand
                    dXdt[i] += share * actual
    return dXdt

def run_simulation(X0, W, duration):
    t_eval = np.linspace(0, duration, int(duration*5))
    X0_ext = np.zeros(N_ext)
    X0_ext[:N_orig] = X0
    X0_ext[6] = 0.0 
    
    sol = solve_ivp(dynamics, [0, duration], X0_ext, args=(W,), t_eval=t_eval, method='RK45')
    return sol.t, sol.y

# ==================== 4. 主程序：绘图 (紧凑优化版) ====================
W_final = get_grandmother_network()

dim_color = ['Red', 'Ylw']
dim_shape = ['Long', 'Rnd']
dim_taste = ['Swt', 'Sour']
feature_map = {n: i for i, n in enumerate(nodes_original)}

combinations = []
combo_names = []
durations = []

for c, s, t in itertools.product(dim_color, dim_shape, dim_taste):
    x = np.zeros(N_orig)
    x[feature_map[c]] = 10.0
    x[feature_map[s]] = 10.0
    x[feature_map[t]] = 10.0
    combinations.append(x)
    name = f"{c}\n{s}\n{t}"
    combo_names.append(name)
    
    if c == 'Red' and s == 'Long' and t == 'Sour':
        durations.append(100)
    else:
        durations.append(30)

sim_results = []
for i, X0 in enumerate(combinations):
    sim_results.append(run_simulation(X0, W_final, duration=durations[i]))

# --- 开始绘图 ---
# 修改1: 减小高度 (24, 28) -> (24, 22)
fig = plt.figure(figsize=(24, 22), facecolor='white')
# 修改2: 调整比例，顶部占 32%, 底部占 68%
gs = fig.add_gridspec(2, 1, height_ratios=[0.32, 0.68], hspace=0.15)

# === A. 拓扑图 (Topology) ===
ax_topo = fig.add_subplot(gs[0])
G = nx.DiGraph()
G.add_nodes_from(nodes_extended)

pos = {
    'Red': (-0.5, 0.866), 'Ylw': (0.5, 0.866),
    'Rnd': (-1.0, 0.0),   'Long': (1.0, 0.0),
    'Swt': (-0.5, -0.866),'Sour': (0.5, -0.866),
    'G_Lem': (0.0, 0.0)
}

nx.draw_networkx_nodes(G, pos, node_color=node_colors, node_size=2800, 
                       edgecolors=['#d4af37' if n=='G_Lem' else '#666666' for n in nodes_extended], 
                       linewidths=3, ax=ax_topo)
nx.draw_networkx_labels(G, pos, font_size=12, font_weight='bold', ax=ax_topo)

# 1. 绘制背景线 (Background Links)
for i in range(N_orig):
    for j in range(N_orig):
        w = W_final[i, j]
        if abs(w) > 0.02:
            start, end = pos[nodes_extended[i]], pos[nodes_extended[j]]
            color = '#2ca02c' if w < 0 else '#d62728' 
            arrow = FancyArrowPatch(posA=start, posB=end, arrowstyle='-|>',
                                    connectionstyle='arc3,rad=0.1',
                                    mutation_scale=10, color=color,
                                    linewidth=1.5, alpha=0.3,
                                    shrinkA=20, shrinkB=20)
            ax_topo.add_patch(arrow)

# 2. 绘制 G_Lem 连线 (Foreground)
g_idx = 6
for i in range(N_ext):
    if i == g_idx: continue
    
    w_out = W_final[g_idx, i] # G -> Node
    w_in = W_final[i, g_idx]  # Node -> G
    
    if abs(w_out) < 0.01 and abs(w_in) < 0.01: continue
    
    target_node = nodes_extended[i]
    start, end = pos['G_Lem'], pos[target_node]
    
    color = '#2ca02c' if w_out < 0 else '#d62728'
    is_bidirectional = (abs(w_out) > 0.01 and abs(w_in) > 0.01)
    
    if is_bidirectional:
        arrow = FancyArrowPatch(posA=start, posB=end, arrowstyle='<|-|>',
                                mutation_scale=25, color=color,
                                linewidth=4, alpha=1.0, 
                                shrinkA=25, shrinkB=25, zorder=10)
        ax_topo.add_patch(arrow)
    else:
        if w_out > 0: 
             arrow = FancyArrowPatch(posA=end, posB=start, arrowstyle='-|>',
                                    mutation_scale=25, color=color,
                                    linewidth=4, alpha=1.0, 
                                    shrinkA=25, shrinkB=25, zorder=10)
        else: 
             arrow = FancyArrowPatch(posA=start, posB=end, arrowstyle='-|>',
                                    mutation_scale=25, color=color,
                                    linewidth=4, alpha=1.0, 
                                    shrinkA=25, shrinkB=25, zorder=10)
        ax_topo.add_patch(arrow)

ax_topo.set_title("(A) Network Topology: Grandmother Cell Implanted (Center)", fontsize=18, fontweight='bold')
custom_lines = [
    Line2D([0], [0], color='#2ca02c', lw=4, label='Mutual Support (Green)'),
    Line2D([0], [0], color='#d62728', lw=4, label='Mutual Inhibition (Red)'),
    Line2D([0], [0], color='#d62728', lw=4, linestyle='-', marker='>', label='Resource Flow (Swt->G)'),
    Line2D([0], [0], marker='o', color='w', markerfacecolor='#d4af37', markersize=15, label='G-Cell (Lemon)')
]
ax_topo.legend(handles=custom_lines, loc='upper right', fontsize=12)
ax_topo.axis('off')
ax_topo.set_xlim(-1.3, 1.3)
ax_topo.set_ylim(-1.1, 1.1)

# === B. 16宫格动力学 (布局优化) ===
fig.text(0.5, 0.65, "Cognitive Dynamics: Eliminating Illusions while Preserving Memories", 
         ha='center', va='center', fontsize=20, fontweight='bold')

# 修改3: 使用 2x4 案例网格
gs_cases = gs[1].subgridspec(2, 4, hspace=0.35, wspace=0.25)

def get_status(final_state):
    is_apple = final_state[0]>3 and final_state[3]>3 and final_state[4]>3
    is_banana = final_state[1]>3 and final_state[2]>3 and final_state[4]>3
    is_lemon = final_state[1]>3 and final_state[3]>3 and final_state[5]>3
    g_active = final_state[6] > 2
    is_pseudo = final_state[1]>2 and final_state[3]>2 and final_state[4]>2
    
    if is_apple: return "→ Apple", '#d62728'
    if is_banana: return "→ Banana", '#e6b800'
    if is_lemon: 
        if g_active: return "→ Lemon + G-Cell", '#cccc00'
        return "→ Lemon", '#cccc00'
    if is_pseudo: return "→ Pseudo Exists!", '#4b0082'
    if final_state[1]>3 and final_state[3]>3 and final_state[4]<2 and g_active:
        return "→ Corrected to Lemon-like", '#cccc00'
    if np.max(final_state) < 2.0: return "→ Extinguished", 'gray'
    return "→ Mixed/Transition", 'gray'

for i in range(8):
    t, y = sim_results[i]
    final_state = y[:, -1]
    name = combo_names[i]
    status_text, title_color = get_status(final_state)
    
    # 计算网格位置
    row = i // 4
    col = i % 4
    
    # 修改4: 每个案例内部包含 Bar 和 Line，hspace=0.05 极度紧凑
    gs_inner = gs_cases[row, col].subgridspec(2, 1, height_ratios=[0.8, 1.2], hspace=0.05)
    
    # 1. Bar Chart
    ax_bar = fig.add_subplot(gs_inner[0])
    ax_bar.bar(nodes_extended, final_state, color=node_colors, edgecolor='black', linewidth=1)
    ax_bar.set_facecolor('white')
    ax_bar.set_title(f"Input: {name.replace(chr(10), '+')}\n{status_text}", fontsize=11, fontweight='bold', color=title_color)
    ax_bar.set_ylim(0, 18)
    ax_bar.tick_params(axis='x', labelbottom=False) # 隐藏 X 轴标签
    ax_bar.grid(axis='y', linestyle='--', alpha=0.3)
    if final_state[6] > 1.0:
        ax_bar.get_children()[6].set_linewidth(2)
        ax_bar.get_children()[6].set_edgecolor('#b8860b')
    if col > 0: ax_bar.set_yticklabels([]) # 仅第一列显示刻度

    # 2. Line Chart
    ax_line = fig.add_subplot(gs_inner[1])
    styles = ['-', '-', '-', '--', '--', '--', '-.']
    for n_idx, color in enumerate(line_colors):
        label = nodes_extended[n_idx] if i == 0 else None
        lw = 3.0 if n_idx == 6 else 2.5
        ax_line.plot(t, y[n_idx, :], color=color, lw=lw, label=label, linestyle=styles[n_idx])
    
    ax_line.set_facecolor('white')
    ax_line.set_ylim(0, 20)
    current_dur = durations[i]
    ax_line.set_xlim(0, current_dur) 
    ax_line.grid(True, linestyle='--', alpha=0.3)
    ax_line.tick_params(axis='x', rotation=45)
    if col > 0: ax_line.set_yticklabels([]) # 仅第一列显示刻度
    
    if current_dur == 100:
        ax_line.text(50, 15, "Slow Convergence", color='#e6b800', fontweight='bold', ha='center',
                     bbox=dict(facecolor='white', edgecolor='#e6b800', boxstyle='round,pad=0.2'))
    if "Corrected" in status_text:
         ax_line.text(15, 15, "Illusion Destroyed!", color='#d4af37', fontweight='bold', ha='center',
                    bbox=dict(facecolor='white', edgecolor='#d4af37', boxstyle='round,pad=0.2'))

legend_lines = [Line2D([0], [0], color=c, lw=3) for c in line_colors]
fig.legend(legend_lines, nodes_extended, loc='lower center', ncol=7, bbox_to_anchor=(0.5, 0.01), fontsize=14, frameon=True, edgecolor='black')

plt.savefig('Final_Grandmother_Dashboard_Compact.png', dpi=150, bbox_inches='tight')
plt.show()