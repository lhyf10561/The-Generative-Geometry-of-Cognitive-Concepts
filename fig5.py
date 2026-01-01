import numpy as np
import matplotlib.pyplot as plt
import networkx as nx
import seaborn as sns
from scipy.integrate import solve_ivp
from matplotlib.patches import FancyArrowPatch
from matplotlib.lines import Line2D
from matplotlib.colors import LinearSegmentedColormap
import itertools

# ==================== 1. 基础定义与配置 ====================
nodes = ['Red', 'Ylw', 'Long', 'Rnd', 'Swt', 'Sour']
node_labels = {'Red': 'Red', 'Ylw': 'Yellow', 'Long': 'Long', 'Rnd': 'Round', 'Swt': 'Sweet', 'Sour': 'Sour'}
N = 6

# 视觉配置
bar_colors = ['#ff9999', '#ffff99', '#99ff99', '#ccffcc', '#ffcc99', '#ffffcc']
line_colors = ['#d62728', '#e6b800', '#2ca02c', '#3cb371', '#ff7f0e', '#bcbd22']

patterns = {
    'Apple':  np.array([1, 0, 0, 1, 1, 0]), 
    'Banana': np.array([0, 1, 1, 0, 1, 0]), 
    'Lemon':  np.array([0, 1, 0, 1, 0, 1]), 
}

# ==================== 2. 训练核心 ====================
def train_network_integrated(alpha=0.12, max_epochs=800):
    W = np.zeros((N, N))
    P_estimate = np.zeros((N, N))
    observation_count = np.zeros(N)
    
    # History 记录全局指标
    history = {'epochs': [], 'avg_share': [], 'avg_plunder': [], 'avg_confidence': []}
    
    np.random.seed(42)
    
    for epoch in range(max_epochs):
        name = np.random.choice(list(patterns.keys()))
        pattern = patterns[name]
        X_input = pattern * 10.0 + np.random.normal(0, 0.2, N)
        
        tau = 80
        for i in range(N):
            if X_input[i] > 5.0:
                observation_count[i] += 1
        confidence = 1.0 - np.exp(-observation_count / tau)
        
        lr = 0.05
        for i in range(N):
            if X_input[i] > 5.0:
                for j in range(N):
                    if i == j: continue
                    target = 1.0 if X_input[j] > 5.0 else 0.0
                    P_estimate[i, j] += lr * (target - P_estimate[i, j])
        
        prob_threshold = 0.2
        for i in range(N):
            for j in range(N):
                if i == j: continue
                p = P_estimate[i, j]
                c = confidence[i]
                
                if p > prob_threshold:
                    W[i, j] = -alpha * p * c * 0.8 
                else:
                    W[i, j] = alpha * (1.0 - p) * 1.2 * c
        
        if epoch % 10 == 0:
            history['epochs'].append(epoch)
            share_links = W[W < 0]
            avg_share = np.mean(np.abs(share_links)) if len(share_links) > 0 else 0
            history['avg_share'].append(avg_share)
            
            plunder_links = W[W > 0]
            avg_plunder = np.mean(plunder_links) if len(plunder_links) > 0 else 0
            history['avg_plunder'].append(avg_plunder)
            history['avg_confidence'].append(np.mean(confidence))

    return W, history

# ==================== 3. 动力学模型 ====================
def dynamics(t, X, W):
    X = np.maximum(X, 0)
    dXdt = np.zeros(N)
    S = np.maximum(0, -W)
    P = np.maximum(0, W)
    
    sharing_inflow = S.T @ X
    sharing_outflow = X * np.sum(S, axis=1)
    dXdt += sharing_inflow - sharing_outflow
    
    for j in range(N):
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

def run_simulation(X0, W, duration=30):
    t_eval = np.linspace(0, duration, 150)
    sol = solve_ivp(dynamics, [0, duration], X0, args=(W,), t_eval=t_eval, method='RK45')
    return sol.t, sol.y

# ==================== 4. 数据生成 ====================
print("1. Training Network...")
W_final, hist = train_network_integrated(alpha=0.12)

print("2. Simulating 8 Cognitive Combinations...")
dim_color = ['Red', 'Ylw']
dim_shape = ['Long', 'Rnd']
dim_taste = ['Swt', 'Sour']
feature_map = {n: i for i, n in enumerate(nodes)}

combinations = []
combo_names = []

for c, s, t in itertools.product(dim_color, dim_shape, dim_taste):
    x = np.zeros(N)
    x[feature_map[c]] = 10.0
    x[feature_map[s]] = 10.0
    x[feature_map[t]] = 10.0
    combinations.append(x)
    combo_names.append(f"{c}\n{s}\n{t}")

sim_results = []
for X0 in combinations:
    sim_results.append(run_simulation(X0, W_final, duration=30))

# ==================== 5. 巨型仪表盘绘制 (紧凑优化版) ====================
print("3. Plotting Optimized Compact Dashboard...")

# 修改1: 减小总高度 (24, 32) -> (24, 20)
fig = plt.figure(figsize=(24, 20), facecolor='white')

# 修改2: 调整主网格比例，压缩中间空白
# 顶部占 38%, 底部占 62%, hspace 减少到 0.15
gs_main = fig.add_gridspec(2, 1, height_ratios=[0.38, 0.62], hspace=0.15)
gs_top = gs_main[0].subgridspec(1, 3, wspace=0.2)

# === Panel A: Global Structural Evolution ===
ax1 = fig.add_subplot(gs_top[0])
ax1.plot(hist['epochs'], hist['avg_plunder'], '#d62728', lw=3, label='Global Avg Plunder')
ax1.plot(hist['epochs'], hist['avg_share'], '#2ca02c', lw=3, label='Global Avg Share')
ax1.plot(hist['epochs'], np.zeros_like(hist['epochs']), 'k--', alpha=0.3)
ax1_twin = ax1.twinx()
ax1_twin.plot(hist['epochs'], hist['avg_confidence'], color='#ff7f0e', linestyle='--', lw=2, label='Mean Confidence')
ax1.set_title("(A) Global Structural Evolution", fontsize=16, fontweight='bold')
ax1.set_xlabel("Epochs")
ax1.set_ylabel("Avg Connection Strength (|W|)")
ax1_twin.set_ylabel("Mean Confidence")
lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax1_twin.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, loc='center right', framealpha=0.9)
ax1.grid(True, alpha=0.3)

# === Panel B: Learned Semantic Topology ===
ax2 = fig.add_subplot(gs_top[1])
pos = {'Red': (-0.5, 0.8), 'Ylw': (0.5, 0.8), 'Long': (0.8, 0.0), 'Rnd': (-0.8, 0.0), 'Swt': (-0.5, -0.8), 'Sour': (0.5, -0.8)}
colors = ['#ff9999', '#ffff99', '#99ff99', '#ccffcc', '#ffcc99', '#ffffcc']
G = nx.DiGraph(); G.add_nodes_from(nodes)
nx.draw_networkx_nodes(G, pos, node_color=colors, node_size=2500, edgecolors='#666666', linewidths=2, ax=ax2)
nx.draw_networkx_labels(G, pos, labels=node_labels, font_size=12, font_weight='bold', ax=ax2)
for i in range(N):
    for j in range(N):
        w = W_final[i, j]
        if abs(w) > 0.02:
            start, end = pos[nodes[i]], pos[nodes[j]]
            width = abs(w) * 20.0
            color, rad, z = ('#2ca02c', 0.15, 1) if w < 0 else ('#d62728', -0.15, 2)
            arrow = FancyArrowPatch(posA=start, posB=end, arrowstyle='-|>', connectionstyle=f'arc3,rad={rad}',
                                    mutation_scale=15+width, color=color, linewidth=width, alpha=0.8, shrinkA=25, shrinkB=25, zorder=z)
            ax2.add_patch(arrow)
ax2.set_title("(B) Learned Semantic Topology", fontsize=16, fontweight='bold')
ax2.axis('off'); ax2.set_xlim(-1.2, 1.2); ax2.set_ylim(-1.2, 1.2)

# === Panel C: Heatmap ===
ax3 = fig.add_subplot(gs_top[2])
cmap_custom = LinearSegmentedColormap.from_list('GnRd', ['#2ca02c', 'white', '#d62728'], N=256)
sns.heatmap(W_final, cmap=cmap_custom, center=0, vmin=-0.15, vmax=0.15, square=True,
            xticklabels=nodes, yticklabels=nodes, annot=True, fmt=".2f", cbar=False, ax=ax3)
ax3.set_title("(C) Weight Matrix Interaction", fontsize=16, fontweight='bold')

# === 下半部分：动力学 (布局优化) ===
# 标题位置调整
fig.text(0.5, 0.08, "Cognitive Dynamics Analysis: 8 Input Combinations (Final State & Time Series)", 
         ha='center', va='center', fontsize=20, fontweight='bold')

# 修改3: 使用嵌套网格，让Bar和Line紧密耦合
# 2行4列的"案例容器"
gs_cases = gs_main[1].subgridspec(2, 4, hspace=0.35, wspace=0.25) 

def get_status(final_state):
    is_apple = final_state[0]>3 and final_state[3]>3 and final_state[4]>3
    is_banana = final_state[1]>3 and final_state[2]>3 and final_state[4]>3
    is_lemon = final_state[1]>3 and final_state[3]>3 and final_state[5]>3
    is_pseudo = final_state[1]>2 and final_state[3]>2 and final_state[4]>2
    
    if is_apple: return "→ Apple", '#d62728'
    if is_banana: return "→ Banana", '#e6b800'
    if is_lemon: return "→ Lemon", '#cccc00'
    if is_pseudo: return "→ Pseudo (Ylw+Rnd+Swt)", '#4b0082'
    
    if np.max(final_state) < 2.0: return "→ Extinguished", 'gray'
    return "→ Mixed/Transition", 'gray'

for i in range(8):
    t, y = sim_results[i]
    final_state = y[:, -1]
    name = combo_names[i]
    status_text, title_color = get_status(final_state)
    
    # 确定在 2x4 网格中的位置
    row = i // 4
    col = i % 4
    
    # 修改4: 每个案例内部再分 Bar 和 Line，hspace=0.05 极度紧凑
    gs_inner = gs_cases[row, col].subgridspec(2, 1, height_ratios=[0.9, 1.3], hspace=0.05)
    
    # Bar Chart (Top)
    ax_bar = fig.add_subplot(gs_inner[0])
    ax_bar.bar(nodes, final_state, color=bar_colors, edgecolor='black', linewidth=1)
    ax_bar.set_facecolor('white')
    ax_bar.set_title(f"Input: {name.replace(chr(10), '+')}\n{status_text}", fontsize=11, fontweight='bold', color=title_color)
    ax_bar.set_ylim(0, 18)
    ax_bar.tick_params(axis='x', labelbottom=False) # 移除X轴标签
    ax_bar.grid(axis='y', linestyle='--', alpha=0.3)
    if col > 0: ax_bar.set_yticklabels([]) # 仅第一列显示刻度

    # Line Chart (Bottom)
    ax_line = fig.add_subplot(gs_inner[1])
    styles = ['-', '-', '-', '--', '--', '--']
    for n_idx, color in enumerate(line_colors):
        label = nodes[n_idx] if i == 0 else None
        ax_line.plot(t, y[n_idx, :], color=color, lw=2.5, label=label, linestyle=styles[n_idx])
    
    ax_line.set_facecolor('white')
    ax_line.set_ylim(0, 20)
    ax_line.set_xlim(0, 30) 
    ax_line.grid(True, linestyle='--', alpha=0.3)
    ax_line.tick_params(axis='x', rotation=45)
    if col > 0: ax_line.set_yticklabels([]) # 仅第一列显示刻度
    
    if "Pseudo" in status_text:
        ax_line.text(15, 15, "Combinatorial Attractor!", color='purple', fontweight='bold', ha='center',
                    bbox=dict(facecolor='white', edgecolor='purple', boxstyle='round,pad=0.2'))

legend_lines = [Line2D([0], [0], color=c, lw=3) for c in line_colors]
# 调整 Legend 位置，因为图变短了
fig.legend(legend_lines, nodes, loc='lower center', ncol=6, bbox_to_anchor=(0.5, 0.01), fontsize=14, frameon=True, edgecolor='black')

plt.savefig('Integrated_Cognitive_Dashboard_Compact.png', dpi=150, bbox_inches='tight')
plt.show()