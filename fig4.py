"""
阵营生长 - 置信度因子版本
布局：严格按照"阵营对抗.py"的环形布局
掩码：严格按照用户提供的矩阵
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import networkx as nx
from matplotlib.patches import FancyArrowPatch, Rectangle
from matplotlib.lines import Line2D

# ==================== 1. 基础设置 ====================
N = 10
nodes = range(N)
nodes_A = [0, 1, 2, 3, 4]
nodes_B = [5, 6, 7, 8, 9]

# 严格按照用户提供的矩阵设置掩码
W_mask = np.array([
    [0.000, -0.200, 0.000, 0.000, -0.200, 0.000, 0.000, 0.100, 0.100, 0.000],
    [-0.200, 0.000, -0.200, 0.000, -0.200, 0.000, 0.100, 0.000, 0.000, 0.000],
    [0.000, -0.200, 0.000, -0.200, 0.000, 0.000, 0.000, 0.000, 0.000, 0.000],
    [0.000, 0.000, -0.200, 0.000, -0.200, 0.000, 0.000, 0.000, 0.000, 0.000],
    [-0.200, -0.200, 0.000, -0.200, 0.000, 0.000, 0.000, 0.000, 0.000, 0.100],
    [0.000, 0.000, 0.000, 0.000, 0.000, 0.000, -0.200, 0.000, 0.000, -0.200],
    [0.000, 0.100, 0.000, 0.000, 0.000, -0.200, 0.000, -0.200, 0.000, -0.200],
    [0.100, 0.000, 0.000, 0.000, 0.000, 0.000, -0.200, 0.000, -0.200, 0.000],
    [0.100, 0.000, 0.000, 0.000, 0.000, 0.000, 0.000, -0.200, 0.000, -0.200],
    [0.000, 0.000, 0.000, 0.000, 0.100, -0.200, -0.200, 0.000, -0.200, 0.000]
])
Connectivity_Mask = (np.abs(W_mask) > 1e-5).astype(float)

# 定义样本
patterns = {
    'Faction_A': np.array([1, 1, 1, 1, 1, 0, 0, 0, 0, 0]),
    'Faction_B': np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1]),
}

# ==================== 2. 严格按照阵营对抗.py的环形布局 ====================
pos = {}
for i, n in enumerate(nodes_A):
    pos[n] = np.array([-0.5 + 0.3 * np.cos(2 * np.pi * i / 5),
                        0.3 * np.sin(2 * np.pi * i / 5)])
for i, n in enumerate(nodes_B):
    pos[n] = np.array([0.5 + 0.3 * np.cos(2 * np.pi * i / 5),
                       0.3 * np.sin(2 * np.pi * i / 5)])

# ==================== 3. 带置信度的Hebb学习 ====================
def masked_hebbian_with_confidence(
    alpha=0.25,
    lr=0.05,
    threshold=0.5,
    max_epochs=800,
    prob_threshold=0.2,
    tau=80
):
    W = np.zeros((N, N))
    P_estimate = np.zeros((N, N))
    observation_count = np.zeros(N)
    np.random.seed(42)
    
    history = {
        'intra_share': [],
        'inter_plunder': [],
        'noise': [],
        'confidence': []
    }
    
    for epoch in range(max_epochs):
        name = np.random.choice(list(patterns.keys()))
        pattern = patterns[name]
        X_input = pattern * 1.0 + np.random.normal(0, 0.15, N)
        
        for i in range(N):
            if X_input[i] > threshold:
                observation_count[i] += 1
        
        confidence = 1 - np.exp(-observation_count / tau)
        
        for i in range(N):
            if X_input[i] > threshold:
                for j in range(N):
                    if i == j:
                        continue
                    target = 1.0 if X_input[j] > threshold else 0.0
                    P_estimate[i, j] += lr * (target - P_estimate[i, j])
        
        for i in range(N):
            for j in range(N):
                if Connectivity_Mask[i, j] == 0:
                    W[i, j] = 0
                    continue
                
                p_val = P_estimate[i, j]
                if p_val > prob_threshold:
                    W[i, j] = -alpha * p_val * confidence[i]
                else:
                    W[i, j] = alpha * (1.0 - p_val) * 0.7 * confidence[i]
        
        if epoch % 10 == 0:
            w_intra_share = []
            w_inter_plunder = []
            w_noise = []
            
            rows, cols = np.where(Connectivity_Mask > 0)
            for r, c in zip(rows, cols):
                val = W[r, c]
                if abs(val) < 0.005:
                    continue
                
                is_intra = (r in nodes_A and c in nodes_A) or (r in nodes_B and c in nodes_B)
                
                if is_intra and val < 0:
                    w_intra_share.append(abs(val))
                elif not is_intra and val > 0:
                    w_inter_plunder.append(val)
                else:
                    w_noise.append(abs(val))
            
            history['intra_share'].append(np.mean(w_intra_share) if w_intra_share else 0)
            history['inter_plunder'].append(np.mean(w_inter_plunder) if w_inter_plunder else 0)
            history['noise'].append(np.mean(w_noise) if w_noise else 0)
            history['confidence'].append(np.mean(confidence))
    
    return W, confidence, history


# ==================== 4. 执行仿真 ====================
print("正在运行置信度版结构生长仿真...")
W_final, confidence_final, hist = masked_hebbian_with_confidence()

# ==================== 5. 绘图函数 ====================
def draw_topology(ax, W_matrix, show_mask=False, title=""):
    """绘制拓扑图"""
    G = nx.DiGraph()
    G.add_nodes_from(nodes)
    
    # 收集所有需要绘制的边
    edges_to_draw = []
    
    for i in range(N):
        for j in range(i + 1, N):  # 只遍历上三角，避免重复
            if show_mask:
                # 显示mask
                has_ij = Connectivity_Mask[i, j] > 0
                has_ji = Connectivity_Mask[j, i] > 0
                
                if has_ij or has_ji:
                    is_bidir = has_ij and has_ji
                    edges_to_draw.append((i, j, is_bidir, 'mask', 0, 0))
            else:
                # 显示学习后的权重
                has_ij = Connectivity_Mask[i, j] > 0
                has_ji = Connectivity_Mask[j, i] > 0
                
                if not has_ij and not has_ji:
                    continue
                
                w_ij = W_matrix[i, j] if has_ij else 0
                w_ji = W_matrix[j, i] if has_ji else 0
                
                threshold = 0.02
                valid_ij = abs(w_ij) > threshold
                valid_ji = abs(w_ji) > threshold
                
                if not valid_ij and not valid_ji:
                    continue
                
                is_bidir = valid_ij and valid_ji
                edges_to_draw.append((i, j, is_bidir, 'weight', w_ij, w_ji))
    
    # 绘制边
    for edge_info in edges_to_draw:
        i, j, is_bidir, mode, w_ij, w_ji = edge_info
        
        if mode == 'mask':
            # 灰色虚线
            if is_bidir:
                arrow = FancyArrowPatch(
                    posA=pos[i], posB=pos[j],
                    arrowstyle='<|-|>',
                    mutation_scale=15,
                    color='gray',
                    linewidth=1.5,
                    linestyle='--',
                    connectionstyle='arc3,rad=0',
                    shrinkA=12, shrinkB=12,
                    alpha=0.6
                )
            else:
                # 单向边（根据mask确定方向）
                if Connectivity_Mask[i, j] > 0:
                    start, end = i, j
                else:
                    start, end = j, i
                arrow = FancyArrowPatch(
                    posA=pos[start], posB=pos[end],
                    arrowstyle='-|>',
                    mutation_scale=15,
                    color='gray',
                    linewidth=1.5,
                    linestyle='--',
                    connectionstyle='arc3,rad=0',
                    shrinkA=12, shrinkB=12,
                    alpha=0.6
                )
            ax.add_patch(arrow)
        
        else:
            # 红绿实线
            if is_bidir and ((w_ij > 0) == (w_ji > 0)):
                # 双向同类型
                color = '#d62728' if w_ij > 0 else '#2ca02c'
                width = 1.5
                arrow = FancyArrowPatch(
                    posA=pos[i], posB=pos[j],
                    arrowstyle='<|-|>',
                    mutation_scale=18,
                    color=color,
                    linewidth=width,
                    connectionstyle='arc3,rad=0',
                    shrinkA=12, shrinkB=12,
                    alpha=0.85
                )
                ax.add_patch(arrow)
            else:
                # 单向或异类双向
                if abs(w_ij) > 0.02:
                    color = '#d62728' if w_ij > 0 else '#2ca02c'
                    width = 1.5
                    rad = 0.15 if is_bidir else 0
                    arrow = FancyArrowPatch(
                        posA=pos[i], posB=pos[j],
                        arrowstyle='-|>',
                        mutation_scale=18,
                        color=color,
                        linewidth=width,
                        connectionstyle=f'arc3,rad={rad}',
                        shrinkA=12, shrinkB=12,
                        alpha=0.85
                    )
                    ax.add_patch(arrow)
                
                if abs(w_ji) > 0.02:
                    color = '#d62728' if w_ji > 0 else '#2ca02c'
                    width = 1.5
                    rad = -0.15 if is_bidir else 0
                    arrow = FancyArrowPatch(
                        posA=pos[j], posB=pos[i],
                        arrowstyle='-|>',
                        mutation_scale=18,
                        color=color,
                        linewidth=width,
                        connectionstyle=f'arc3,rad={rad}',
                        shrinkA=12, shrinkB=12,
                        alpha=0.85
                    )
                    ax.add_patch(arrow)
    
    # 绘制节点
    nx.draw_networkx_nodes(G, pos, nodelist=nodes_A, node_color='#ff9999',
                           node_size=600, edgecolors='#cc0000', linewidths=2, ax=ax)
    nx.draw_networkx_nodes(G, pos, nodelist=nodes_B, node_color='#9999ff',
                           node_size=600, edgecolors='#0000cc', linewidths=2, ax=ax)
    
    # 节点标签 (显示1-10)
    labels = {n: str(n + 1) for n in nodes}
    nx.draw_networkx_labels(G, pos, labels=labels, font_size=10, font_weight='bold', ax=ax)
    
    ax.set_title(title, fontsize=13, fontweight='bold')
    ax.set_xlim(-1.0, 1.0)
    ax.set_ylim(-0.6, 0.6)
    ax.set_aspect('equal')
    ax.axis('off')


# ==================== 6. 综合绘图 ====================
fig = plt.figure(figsize=(16, 12))
gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.2], hspace=0.3, wspace=0.2)

# --- 子图 A: 结构纯度演化曲线 ---
ax1 = fig.add_subplot(gs[0, 0])
epochs = np.arange(len(hist['intra_share'])) * 10

ln1 = ax1.plot(epochs, hist['intra_share'], '#2ca02c', lw=3, label='Intra-Faction Sharing')
ln2 = ax1.plot(epochs, hist['inter_plunder'], '#d62728', lw=3, label='Inter-Faction Plunder')

# 只有当noise有非零值时才绘制和加入图例
lns = ln1 + ln2
if max(hist['noise']) > 0.01:
    ln3 = ax1.plot(epochs, hist['noise'], 'gray', ls='--', lw=2, alpha=0.5, label='Noise/Errors')
    lns = lns + ln3

ax1.set_xlabel("Epochs", fontsize=11)
ax1.set_ylabel("Avg Connection Strength", fontsize=11)
ax1.set_ylim(bottom=0)

ax1_twin = ax1.twinx()
ln4 = ax1_twin.plot(epochs, hist['confidence'], '#1f77b4', lw=2, ls=':', label='Confidence')
ax1_twin.set_ylabel("Confidence", color='#1f77b4', fontsize=11)
ax1_twin.tick_params(axis='y', labelcolor='#1f77b4')
ax1_twin.set_ylim([0, 1.1])

lns = lns + ln4
labs = [l.get_label() for l in lns]
ax1.legend(lns, labs, loc='center right', fontsize=9)
ax1.set_title("(A) Evolution of Structural Purity", fontsize=13, fontweight='bold')
ax1.grid(True, alpha=0.3)

# --- 子图 B: 邻接矩阵热力图 ---
ax2 = fig.add_subplot(gs[0, 1])
sns.heatmap(W_final, cmap='RdYlGn_r', center=0, vmin=-0.25, vmax=0.25, square=True,
            cbar_kws={"label": "Weight"}, ax=ax2)
ax2.set_title("(B) Final Adjacency Matrix", fontsize=13, fontweight='bold')
ax2.set_xlabel("Target Node", fontsize=11)
ax2.set_ylabel("Source Node", fontsize=11)

for i in [0, 5]:
    rect = Rectangle((i, i), 5, 5, fill=False, ec='#2ca02c', lw=2.5, ls='--')
    ax2.add_patch(rect)
rect_cross1 = Rectangle((5, 0), 5, 5, fill=False, ec='#d62728', lw=2.5, ls='--')
rect_cross2 = Rectangle((0, 5), 5, 5, fill=False, ec='#d62728', lw=2.5, ls='--')
ax2.add_patch(rect_cross1)
ax2.add_patch(rect_cross2)

# --- 子图 C: 物理连接约束 (Mask) ---
ax3 = fig.add_subplot(gs[1, 0])
draw_topology(ax3, W_final, show_mask=True, title="(C) Physical Connectivity Mask")

legend_mask = [
    Line2D([0], [0], marker='o', color='w', mfc='#ff9999', mec='#cc0000', label='Faction A', ms=12, mew=2),
    Line2D([0], [0], marker='o', color='w', mfc='#9999ff', mec='#0000cc', label='Faction B', ms=12, mew=2),
    Line2D([0], [0], color='gray', lw=2, ls='--', label='Allowed Connection'),
]
ax3.legend(handles=legend_mask, loc='upper center', bbox_to_anchor=(0.5, -0.05),
           ncol=3, frameon=False, fontsize=10)

# --- 子图 D: 生长完成的拓扑 ---
ax4 = fig.add_subplot(gs[1, 1])
draw_topology(ax4, W_final, show_mask=False, title="(D) Grown Topology")

legend_grown = [
    Line2D([0], [0], marker='o', color='w', mfc='#ff9999', mec='#cc0000', label='Faction A', ms=12, mew=2),
    Line2D([0], [0], marker='o', color='w', mfc='#9999ff', mec='#0000cc', label='Faction B', ms=12, mew=2),
    Line2D([0], [0], color='#2ca02c', lw=3, label='Share'),
    Line2D([0], [0], color='#d62728', lw=3, label='Plunder'),
]
ax4.legend(handles=legend_grown, loc='upper center', bbox_to_anchor=(0.5, -0.05),
           ncol=4, frameon=False, fontsize=10)

plt.savefig('阵营生长_置信度版.png', dpi=200, bbox_inches='tight')
print("图表已保存: 阵营生长_置信度版.png")
plt.show()