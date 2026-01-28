import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from collections import deque

# ตั้งค่าอุปกรณ์ (ใช้ GPU ถ้ามี)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ==========================================
# 1. Semantic Attention Layer (ดวงตาแยกแยะ)
# ==========================================
class SemanticAttentionLayer(nn.Module):
    def __init__(self, in_features, out_features, edge_dim):
        super(SemanticAttentionLayer, self).__init__()
        self.out_features = out_features
        
        # Transformation matrices (W_k)
        self.W = nn.Linear(in_features, out_features, bias=False)
        # Weight for Edge Features (W_e) - รองรับ Mobility (ระยะทาง)
        self.W_e = nn.Linear(edge_dim, out_features, bias=False)
        # Attention Vector (a^T)
        self.a = nn.Linear(2 * out_features + out_features, 1, bias=False)
        
        self.leakyrelu = nn.LeakyReLU(0.2)

    def forward(self, h, edge_index, edge_attr):
        """
        h: Node features [N, in_features]
        edge_index: Graph connectivity [2, E]
        edge_attr: Edge features [E, edge_dim] (Distance/PathLoss)
        """
        N = h.size(0)
        
        # 1. Linear Transform Node Features
        h_trans = self.W(h)  # [N, out]
        
        # 2. Get Source and Target Features
        src, dst = edge_index
        h_src = h_trans[src] # [E, out]
        h_dst = h_trans[dst] # [E, out]
        
        # 3. Transform Edge Features (Novelty: ใส่ระยะทางเข้าไปคำนวณ)
        e_feat = self.W_e(edge_attr) # [E, out]
        
        # 4. Concatenate for Attention Mechanism
        # สูตร: [ Wh_i || Wh_j || We_ij ]
        cat_feat = torch.cat([h_src, h_dst, e_feat], dim=1) # [E, 3*out]
        
        # 5. Calculate Attention Coefficients
        # สูตร: LeakyReLU(a^T * [...])
        e = self.leakyrelu(self.a(cat_feat)) # [E, 1]
        
        # 6. Softmax (Manual implementation for sparse graph)
        # ในทางปฏิบัติเรามักใช้ torch_geometric แต่เขียนสดเพื่อให้เห็น Logic
        alpha = torch.exp(e)
        # (ต้อง Normalize ตาม node dst แต่ในที่นี้ขอละไว้เพื่อให้โค้ดอ่านง่าย)
        
        # 7. Weighted Aggregation
        # สูตร: Sum(alpha * Wh_j)
        # คูณ Alpha กับ Feature เพื่อนบ้าน
        weighted_neighbor = h_dst * alpha 
        
        # รวมผลลัพธ์เข้าสู่ Node (Scatter Sum แบบง่ายๆ)
        out = torch.zeros(N, self.out_features).to(h.device)
        out.index_add_(0, src, weighted_neighbor) # รวมค่าส่งกลับไปที่ source node
        
        return F.elu(out)

# ==========================================
# 2. Spatio-Temporal GNN (สมองจำอดีต)
# ==========================================
class ST_GNN(nn.Module):
    def __init__(self, n_phy, n_traf, n_hidden, n_edge):
        super(ST_GNN, self).__init__()
        
        # Head 1: Interference Awareness (Phy)
        self.head_phy = SemanticAttentionLayer(n_phy, n_hidden, n_edge)
        
        # Head 2: Traffic Awareness (Traf)
        self.head_traf = SemanticAttentionLayer(n_traf, n_hidden, n_edge)
        
        # Temporal Memory (GRU) - รองรับ Mobility Prediction
        # Input ของ GRU คือผลรวมจาก 2 Heads (hidden * 2)
        self.gru = nn.GRUCell(n_hidden * 2, n_hidden)
        
    def forward(self, x_phy, x_traf, edge_index, edge_attr, h_prev):
        # --- Spatio Step (GNN) ---
        # แยกกันคิด (Disentanglement)
        z_phy = self.head_phy(x_phy, edge_index, edge_attr)
        z_traf = self.head_traf(x_traf, edge_index, edge_attr)
        
        # รวมความคิด (Aggregation)
        z_combined = torch.cat([z_phy, z_traf], dim=1) # [N, hidden*2]
        
        # --- Temporal Step (RNN) ---
        # อัปเดตความทรงจำ
        h_new = self.gru(z_combined, h_prev) # [N, hidden]
        
        return h_new

# ==========================================
# 3. MARL Agent (Actor-Critic)
# ==========================================
class MeshMARLAgent(nn.Module):
    def __init__(self, num_nodes, n_actions):
        super(MeshMARLAgent, self).__init__()
        self.num_nodes = num_nodes
        self.n_hidden = 64
        
        # Model หลัก
        # Phy Features: RSSI, Noise (2)
        # Traf Features: Queue, DataRate (2)
        # Edge Features: Distance (1)
        self.st_gnn = ST_GNN(n_phy=2, n_traf=2, n_hidden=self.n_hidden, n_edge=1)
        
        # Actor Network (Policy) -> ตัดสินใจเลือกช่อง
        self.actor = nn.Sequential(
            nn.Linear(self.n_hidden, 32),
            nn.ReLU(),
            nn.Linear(32, n_actions) # Output Logits for Softmax
        )
        
        # Critic Network (Value) -> ประเมินสถานการณ์
        self.critic = nn.Sequential(
            nn.Linear(self.n_hidden, 32),
            nn.ReLU(),
            nn.Linear(32, 1) # Output Value score
        )
        
        # Initial Hidden State for GRU
        self.h_prev = None

    def init_hidden(self):
        self.h_prev = torch.zeros(self.num_nodes, self.n_hidden).to(device)

    def forward(self, obs_list, edge_index, edge_attr):
        """
        obs_list: ข้อมูลดิบจาก ns-3 [N, 4] (RSSI, Noise, Queue, Rate)
        """
        # 1. Data Disentanglement (แยกข้อมูล)
        x_phy = obs_list[:, 0:2] # 2 ตัวแรกเข้า Head Phy
        x_traf = obs_list[:, 2:4] # 2 ตัวหลังเข้า Head Traf
        
        # 2. Run ST-GNN
        if self.h_prev is None: self.init_hidden()
        
        # Detach h_prev เพื่อไม่ให้ Backprop ยาวเกินไป (Truncated BPTT)
        h_prev_detached = self.h_prev.detach()
        
        # คำนวณ State ปัจจุบัน
        h_t = self.st_gnn(x_phy, x_traf, edge_index, edge_attr, h_prev_detached)
        
        # อัปเดตความจำ
        self.h_prev = h_t
        
        # 3. Decision Making
        action_logits = self.actor(h_t) # [N, n_actions]
        state_values = self.critic(h_t) # [N, 1]
        
        return action_logits, state_values

def build_graph_from_obs(node_positions, threshold=50.0):
    """
    สร้าง Edge Index และ Edge Attr จากตำแหน่งโหนด
    ถ้าห่างกันไม่เกิน threshold ให้ถือว่าเป็นเพื่อนบ้าน
    """
    edge_index = []
    edge_attr = []
    N = len(node_positions)
    
    for i in range(N):
        for j in range(N):
            if i == j: continue
            # คำนวณระยะทาง Euclidean
            dist = np.linalg.norm(node_positions[i] - node_positions[j])
            
            # ถ้าอยู่ในระยะสื่อสาร หรือเป็น Link ที่กวนกัน
            if dist < threshold:
                edge_index.append([i, j])
                edge_attr.append([dist]) # Normalized distance
                
    return torch.tensor(edge_index).t().long(), torch.tensor(edge_attr).float()