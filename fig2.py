import numpy as np
import matplotlib.pyplot as plt
import networkx as nx
from scipy.integrate import solve_ivp
import matplotlib.patches as patches

# ==================== 1. 基础设置 ====================
N = 10
# 您的原始 W 矩阵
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

# --- 您的两组初始资源 ---
# 实验 1
X0_case1 = np.array([18, 6, 9.8, 10.2, 10.5, 8.9, 9.0, 10.0, 10.2, 9.8])
# 实验 2
X0_case2 = np.array([14.9, 9.0, 6, 7, 9, 2, 15, 10, 13, 13.5])

# ==================== 2. 动力学内核 ====================
def dynamics_model_constrained(t, X, W):
    X = np.maximum(X, 0)
    dXdt = np.zeros(N)
    S = np.maximum(0, -W)
    P = np.maximum(0, W)
    
    sharing_outflow = X * np.sum(S, axis=1)
    sharing_inflow = S.T @ X
    dXdt += sharing_inflow - sharing_outflow

    for j in range(N):
        plunderers_indices = np.where(P[:, j] > 0)[0]
        if not len(plunderers_indices): continue
        
        total_plunder_demand = np.sum(P[plunderers_indices, j] * X[plunderers_indices])
        if total_plunder_demand > 0:
            max_outflow = X[j] / 0.01
            actual_outflow = min(total_plunder_demand, max_outflow)
            dXdt[j] -= actual_outflow
            for i_p in plunderers_indices:
                share = P[i_p, j] * X[i_p] / total_plunder_demand
                dXdt[i_p] += share * actual_outflow
    return dXdt

def run_simulation(X0):
    t_span = [0, 50]
    t_eval = np.linspace(t_span[0], t_span[1], 1000)
    sol = solve_ivp(dynamics_model_constrained, t_span, X0, args=(W,), t_eval=t_eval, method='RK45')
    return sol.t, sol.y

# ==================== 3. 运行实验 ====================
t1, X1 = run_simulation(X0_case1)
t2, X2 = run_simulation(X0_case2)

# ==================== 4. 绘图代码 ====================
fig = plt.figure(figsize=(24, 10))
gs = fig.add_gridspec(2, 3, width_ratios=[1, 1.2, 1.2], wspace=0.25, hspace=0.3)

# --- 左侧：网络拓扑图 ---
ax_topo = fig.add_subplot(gs[:, 0])

G = nx.DiGraph()
G.add_nodes_from(nodes_A, faction='A')
G.add_nodes_from(nodes_B, faction='B')
pos = {}
# 环形布局
for i, n in enumerate(nodes_A): pos[n] = np.array([-0.5+0.3*np.cos(2*np.pi*i/5), 0.3*np.sin(2*np.pi*i/5)])
for i, n in enumerate(nodes_B): pos[n] = np.array([0.5+0.3*np.cos(2*np.pi*i/5), 0.3*np.sin(2*np.pi*i/5)])

# 绘制拓扑细节
processed = set()
for i in range(N):
    for j in range(N):
        if W[i, j] != 0:
            if (i, j) in processed or (j, i) in processed: continue
            
            is_bidir = (W[j, i] != 0)
            
            # 颜色定义：掠夺=红，分享=绿
            # 样式：全部实线 (solid)
            
            if is_bidir and ((W[i,j]>0) == (W[j,i]>0)): # 同类型双向
                color = '#d62728' if W[i, j] > 0 else '#2ca02c'
                width = 2.0 if W[i, j] > 0 else 1.5
                # 双向直线箭头
                arrow = patches.FancyArrowPatch(pos[j], pos[i], 
                                              arrowstyle='<|-|>', 
                                              mutation_scale=20, 
                                              color=color, 
                                              linestyle='solid', 
                                              linewidth=width,
                                              connectionstyle='arc3,rad=0', # 直线
                                              shrinkA=15, shrinkB=15)
                ax_topo.add_patch(arrow)
            else: # 单向 或 异类双向
                # 绘制 i -> j
                color = '#d62728' if W[i, j] > 0 else '#2ca02c'
                width = 2.0 if W[i, j] > 0 else 1.5
                arrow = patches.FancyArrowPatch(pos[j], pos[i], 
                                              arrowstyle='-|>', 
                                              mutation_scale=20,
                                              color=color, 
                                              linestyle='solid', 
                                              linewidth=width,
                                              connectionstyle='arc3,rad=0', # 统一用直线，简洁
                                              shrinkA=15, shrinkB=15)
                ax_topo.add_patch(arrow)
                
                # 如果是异类双向，再画 j -> i
                if is_bidir: 
                     color2 = '#d62728' if W[j, i] > 0 else '#2ca02c'
                     width2 = 2.0 if W[j, i] > 0 else 1.5
                     # 为了不重叠，这种特殊情况稍微弯曲一点点，或者还是直线重叠？
                     # 您的图中似乎没有异类双向，如果有，用微小弧度区分
                     arrow2 = patches.FancyArrowPatch(pos[i], pos[j], 
                                              arrowstyle='-|>', 
                                              mutation_scale=20,
                                              color=color2, 
                                              linestyle='solid', 
                                              linewidth=width2,
                                              connectionstyle='arc3,rad=0.1', 
                                              shrinkA=15, shrinkB=15)
                     ax_topo.add_patch(arrow2)

            processed.add((i, j)); processed.add((j, i))

nx.draw_networkx_nodes(G, pos, nodelist=nodes_A, node_color='#ff9999', node_size=600, ax=ax_topo)
nx.draw_networkx_nodes(G, pos, nodelist=nodes_B, node_color='#9999ff', node_size=600, ax=ax_topo)
nx.draw_networkx_labels(G, pos, {i:str(i+1) for i in range(N)}, font_weight='bold', ax=ax_topo)
ax_topo.set_title("Network Topology\n(Red=Plunder, Green=Share)", fontsize=16, fontweight='bold', color='black')
ax_topo.axis('off')

# --- 右上：Scenario 1 ---
ax_f1 = fig.add_subplot(gs[0, 1])
ax_n1 = fig.add_subplot(gs[0, 2])

# 阵营
ax_f1.plot(t1, np.sum(X1[nodes_A], axis=0), 'r-', lw=3, label='Faction A')
ax_f1.plot(t1, np.sum(X1[nodes_B], axis=0), 'b-', lw=3, label='Faction B')
ax_f1.set_title("Scenario 1: Faction Dynamics", fontsize=14, fontweight='bold', color='black')
ax_f1.legend(loc='center right')
ax_f1.grid(True, alpha=0.3)

# 节点
for i in nodes_A: ax_n1.plot(t1, X1[i], 'r-', alpha=0.3)
for i in nodes_B: ax_n1.plot(t1, X1[i], 'b-', alpha=0.3)
ax_n1.set_title("Scenario 1: Node Dynamics", fontsize=14, fontweight='bold', color='black')
ax_n1.grid(True, alpha=0.3)

# --- 右下：Scenario 2 ---
ax_f2 = fig.add_subplot(gs[1, 1])
ax_n2 = fig.add_subplot(gs[1, 2])

# 阵营
ax_f2.plot(t2, np.sum(X2[nodes_A], axis=0), 'r-', lw=3, label='Faction A')
ax_f2.plot(t2, np.sum(X2[nodes_B], axis=0), 'b-', lw=3, label='Faction B')
ax_f2.set_title("Scenario 2: Faction Dynamics", fontsize=14, fontweight='bold', color='black')
ax_f2.set_xlabel("Time Step")
ax_f2.legend(loc='center right')
ax_f2.grid(True, alpha=0.3)

# 节点
for i in nodes_A: ax_n2.plot(t2, X2[i], 'r-', alpha=0.3)
for i in nodes_B: ax_n2.plot(t2, X2[i], 'b-', alpha=0.3)
ax_n2.set_title("Scenario 2: Node Dynamics", fontsize=14, fontweight='bold', color='black')
ax_n2.set_xlabel("Time Step")
ax_n2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('final_comparison_layout.png', dpi=150)
print("图表生成完毕！")
plt.show()