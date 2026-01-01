# -*- coding: utf-8 -*-
"""
Created on Mon Dec 29 01:28:23 2025

@author: 奶宝
"""

import numpy as np
import matplotlib.pyplot as plt
import networkx as nx
from scipy.integrate import solve_ivp
from matplotlib.patches import FancyArrowPatch, Circle
from matplotlib.lines import Line2D

# ==================== 1. 动力学内核 (2节点专用版) ====================
def dynamics_2node(t, X, W):
    X = np.maximum(X, 0)
    dXdt = np.zeros(2)
    S = np.maximum(0, -W) # 分享矩阵 (负值)
    P = np.maximum(0, W)  # 掠夺矩阵 (正值)
    
    # 分享流 (Sharing)
    sharing_inflow = S.T @ X
    sharing_outflow = X * np.sum(S, axis=1)
    dXdt += sharing_inflow - sharing_outflow
    
    # 掠夺流 (Plundering)
    for j in range(2): # j 是受害者
        plunderers = np.where(P[:, j] > 0)[0]
        if len(plunderers) > 0:
            demand = np.sum(P[plunderers, j] * X[plunderers])
            if demand > 0:
                actual = min(demand, X[j]/0.01) # 限制流出
                dXdt[j] -= actual
                for i in plunderers: # i 是掠夺者
                    share = P[i, j] * X[i] / demand
                    dXdt[i] += share * actual
    return dXdt

def run_sim(X0, W, duration=20):
    t_eval = np.linspace(0, duration, 100)
    sol = solve_ivp(dynamics_2node, [0, duration], X0, args=(W,), t_eval=t_eval, method='RK45')
    return sol.t, sol.y

# ==================== 2. 绘图配置 ====================
fig = plt.figure(figsize=(20, 18), facecolor='white')
# 布局: 3行. 
# Row 1: 2 col (center aligned conceptually) -> 使用 gridspec 的技巧
# Row 2: 3 col
# Row 3: 3 col
gs = fig.add_gridspec(3, 6, height_ratios=[0.8, 1, 1], hspace=0.4, wspace=0.4)

# 颜色
col_A = '#1f77b4' # 蓝色节点 A
col_B = '#ff7f0e' # 橙色节点 B
col_share = '#2ca02c' # 绿色
col_plunder = '#d62728' # 红色

# 标题
fig.text(0.5, 0.96, "Fundamental Laws of Cognitive Dynamics", 
         ha='center', va='center', fontsize=26, fontweight='bold')
fig.text(0.5, 0.93, "Micro-rules determine Macro-emergence", 
         ha='center', va='center', fontsize=16, color='gray')

# ==================== ROW 1: 基本规则 (The Rules) ====================
# 左图：分享规则
ax_r1 = fig.add_subplot(gs[0, 0:3])
ax_r1.set_xlim(0, 10); ax_r1.set_ylim(0, 4)
ax_r1.axis('off')
ax_r1.set_title("(A) The Law of Sharing (Symbiosis)", fontsize=18, fontweight='bold', color=col_share)

# 画节点
c1 = Circle((3, 2), 0.5, color=col_A, alpha=0.8); ax_r1.add_patch(c1)
c2 = Circle((7, 2), 0.5, color=col_B, alpha=0.8); ax_r1.add_patch(c2)
ax_r1.text(3, 2, "A", ha='center', va='center', color='white', fontweight='bold', fontsize=14)
ax_r1.text(7, 2, "B", ha='center', va='center', color='white', fontweight='bold', fontsize=14)

# 画箭头 (A -> B)
ar1 = FancyArrowPatch((3.6, 2), (6.4, 2), arrowstyle='-|>', mutation_scale=30, color=col_share, lw=4)
ax_r1.add_patch(ar1)
ax_r1.text(5, 2.5, "Resource Flow", ha='center', color=col_share, fontsize=12, fontweight='bold')
ax_r1.text(5, 1.5, "Give if you have", ha='center', color='gray', fontsize=12, style='italic')

# 右图：掠夺规则
ax_r2 = fig.add_subplot(gs[0, 3:6])
ax_r2.set_xlim(0, 10); ax_r2.set_ylim(0, 4)
ax_r2.axis('off')
ax_r2.set_title("(B) The Law of Plundering (Inhibition)", fontsize=18, fontweight='bold', color=col_plunder)

# 画节点
c3 = Circle((3, 2), 0.5, color=col_A, alpha=0.8); ax_r2.add_patch(c3)
c4 = Circle((7, 2), 0.5, color=col_B, alpha=0.8); ax_r2.add_patch(c4)
ax_r2.text(3, 2, "A", ha='center', va='center', color='white', fontweight='bold', fontsize=14)
ax_r2.text(7, 2, "B", ha='center', va='center', color='white', fontweight='bold', fontsize=14)

# 画箭头 (B -> A) 资源从 B 流向 A (因为 A 掠夺 B)
ar2 = FancyArrowPatch((6.4, 2), (3.6, 2), arrowstyle='-|>', mutation_scale=30, color=col_plunder, lw=4)
ax_r2.add_patch(ar2)
ax_r2.text(5, 2.5, "Resource Flow", ha='center', color=col_plunder, fontsize=12, fontweight='bold')
ax_r2.text(5, 1.5, "Take if you are strong", ha='center', color='gray', fontsize=12, style='italic')
ax_r2.text(3, 1.0, "(Predator)", ha='center', color=col_A, fontsize=10)
ax_r2.text(7, 1.0, "(Victim)", ha='center', color=col_B, fontsize=10)


# ==================== ROW 2: 互利共生 (Mutual Sharing) ====================
# 参数
W_share = np.array([[0, -0.15], [-0.15, 0]]) # 双向分享

# 1. 拓扑图
ax_s1 = fig.add_subplot(gs[1, 0:2])
G_s = nx.DiGraph(); G_s.add_nodes_from([0, 1])
pos_s = {0: (-0.5, 0), 1: (0.5, 0)}
nx.draw_networkx_nodes(G_s, pos_s, nodelist=[0], node_color=col_A, node_size=1500, ax=ax_s1)
nx.draw_networkx_nodes(G_s, pos_s, nodelist=[1], node_color=col_B, node_size=1500, ax=ax_s1)
nx.draw_networkx_labels(G_s, pos_s, labels={0:'A', 1:'B'}, font_color='white', font_weight='bold', ax=ax_s1)
# 双向分享箭头
edge_s = FancyArrowPatch(posA=(-0.4, 0), posB=(0.4, 0), arrowstyle='<|-|>', color=col_share, mutation_scale=25, lw=4)
ax_s1.add_patch(edge_s)
ax_s1.set_title("Topology: Mutual Support", fontweight='bold')
ax_s1.axis('off'); ax_s1.set_xlim(-1, 1); ax_s1.set_ylim(-0.5, 0.5)

# 2. 动力学 (A >> B)
ax_s2 = fig.add_subplot(gs[1, 2:4])
t, y = run_sim([10, 2], W_share)
ax_s2.plot(t, y[0], color=col_A, lw=3, label='Node A (Start High)')
ax_s2.plot(t, y[1], color=col_B, lw=3, label='Node B (Start Low)')
ax_s2.set_title("Case 1: A starts stronger", fontweight='bold')
ax_s2.set_ylim(0, 12); ax_s2.grid(True, alpha=0.3)
ax_s2.legend(loc='lower right')

# 3. 动力学 (B >> A)
ax_s3 = fig.add_subplot(gs[1, 4:6])
t, y = run_sim([2, 10], W_share)
ax_s3.plot(t, y[0], color=col_A, lw=3, label='Node A (Start Low)')
ax_s3.plot(t, y[1], color=col_B, lw=3, label='Node B (Start High)')
ax_s3.set_title("Case 2: B starts stronger", fontweight='bold')
ax_s3.set_ylim(0, 12); ax_s3.grid(True, alpha=0.3)
ax_s3.text(10, 6, "Convergence\n(Balance)", ha='center', color='green', fontweight='bold', 
           bbox=dict(facecolor='white', edgecolor='green', boxstyle='round,pad=0.2'))

fig.text(0.02, 0.5, "Mutual Sharing\n(Stability)", rotation=90, va='center', fontsize=16, fontweight='bold', color=col_share)


# ==================== ROW 3: 互相掠夺 (Mutual Plundering) ====================
# 参数
W_plunder = np.array([[0, 0.15], [0.15, 0]]) # 双向掠夺

# 1. 拓扑图
ax_p1 = fig.add_subplot(gs[2, 0:2])
G_p = nx.DiGraph(); G_p.add_nodes_from([0, 1])
nx.draw_networkx_nodes(G_p, pos_s, nodelist=[0], node_color=col_A, node_size=1500, ax=ax_p1)
nx.draw_networkx_nodes(G_p, pos_s, nodelist=[1], node_color=col_B, node_size=1500, ax=ax_p1)
nx.draw_networkx_labels(G_p, pos_s, labels={0:'A', 1:'B'}, font_color='white', font_weight='bold', ax=ax_p1)
# 双向掠夺箭头 (注意：资源流动是双向试图拉取)
edge_p = FancyArrowPatch(posA=(-0.4, 0), posB=(0.4, 0), arrowstyle='<|-|>', color=col_plunder, mutation_scale=25, lw=4)
ax_p1.add_patch(edge_p)
ax_p1.set_title("Topology: Mutual Inhibition", fontweight='bold')
ax_p1.axis('off'); ax_p1.set_xlim(-1, 1); ax_p1.set_ylim(-0.5, 0.5)

# 2. 动力学 (A > B)
ax_p2 = fig.add_subplot(gs[2, 2:4])
t, y = run_sim([7, 5], W_plunder) # A 稍微强一点
ax_p2.plot(t, y[0], color=col_A, lw=3, label='Node A')
ax_p2.plot(t, y[1], color=col_B, lw=3, label='Node B')
ax_p2.set_title("Case 1: A starts stronger (7 vs 5)", fontweight='bold')
ax_p2.set_ylim(0, 14); ax_p2.grid(True, alpha=0.3)
ax_p2.text(15, 1, "B Dies", color=col_B, fontweight='bold')
ax_p2.text(15, 10, "A Wins", color=col_A, fontweight='bold')

# 3. 动力学 (B > A)
ax_p3 = fig.add_subplot(gs[2, 4:6])
t, y = run_sim([5, 7], W_plunder) # B 稍微强一点
ax_p3.plot(t, y[0], color=col_A, lw=3, label='Node A')
ax_p3.plot(t, y[1], color=col_B, lw=3, label='Node B')
ax_p3.set_title("Case 2: B starts stronger (5 vs 7)", fontweight='bold')
ax_p3.set_ylim(0, 14); ax_p3.grid(True, alpha=0.3)
ax_p3.text(15, 1, "A Dies", color=col_A, fontweight='bold')
ax_p3.text(15, 10, "B Wins", color=col_B, fontweight='bold')
ax_p3.text(10, 6, "Winner-Takes-All\n(Bistability)", ha='center', color='red', fontweight='bold', 
           bbox=dict(facecolor='white', edgecolor='red', boxstyle='round,pad=0.2'))

fig.text(0.02, 0.2, "Mutual Plundering\n(Competition)", rotation=90, va='center', fontsize=16, fontweight='bold', color=col_plunder)

plt.savefig('Fig0_Fundamental_Dynamics.png', dpi=150, bbox_inches='tight')
plt.show()