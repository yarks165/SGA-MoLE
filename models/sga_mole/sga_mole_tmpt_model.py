import sys
sys.path.append('./')
from collections import OrderedDict
import torch
import torch.nn as nn
from models.sga_mole.textual_model import TextualModel
from models.sga_mole.sga_mole_visual_model import MoleVisualModel
import torch.nn.functional as F
from torch.nn import LayerNorm
import math

class MoE_Layer(nn.Module):
    def __init__(self, input_dim, output_dim, num_experts=4, rank=8, top_k=2):
        super().__init__()
        self.num_experts = num_experts
        self.rank = rank
        self.top_k = top_k

        # expert
        self.experts_A = nn.Parameter(torch.randn(num_experts, input_dim, rank))
        self.experts_B = nn.Parameter(torch.randn(num_experts, rank, output_dim))
        
        # init
        for i in range(num_experts):
            nn.init.kaiming_uniform_(self.experts_A[i], a=math.sqrt(5))
            nn.init.kaiming_uniform_(self.experts_B[i], a=math.sqrt(5))
        
        # gate
        self.gate = nn.Sequential(
            nn.Linear(input_dim, num_experts),
            nn.LayerNorm(num_experts)
        )
        
        # buffer
        self.register_buffer('gate_weights', None)
        self.register_buffer('expert_mask', None)

    def forward(self, x):
        # input_size: [batch_size, input_dim]
        batch_size = x.size(0)
        # compute gate logits
        gate_logits = self.gate(x)
        # Top-K
        topk_weights, topk_indices = torch.topk(
            gate_logits, k=self.top_k, dim=-1, sorted=False
        )
        gate_weights = F.softmax(topk_weights, dim=-1)
        self.gate_weights = gate_weights.detach()
        expert_mask = F.one_hot(topk_indices, num_classes=self.num_experts).float()
        self.expert_mask = expert_mask.sum(dim=1).mean(dim=0)
        x_expanded = x.unsqueeze(1).expand(-1, self.top_k, -1)
        selected_A = torch.index_select(
            self.experts_A, dim=0, index=topk_indices.view(-1)
        ).view(batch_size, self.top_k, -1, self.rank)
        selected_B = torch.index_select(
            self.experts_B, dim=0, index=topk_indices.view(-1)
        ).view(batch_size, self.top_k, self.rank, -1)
        intermediate = torch.einsum('bki,bkir->bkr', x_expanded, selected_A)
        outputs = torch.einsum('bkr,bkro->bko', intermediate, selected_B)
        return torch.einsum('bko,bk->bo', outputs, gate_weights)

class CustomMultiheadAttention(nn.Module):
    def __init__(self, hidden_size, num_heads, num_experts=4, rank=8, dropout=0.1):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        assert self.head_dim * num_heads == hidden_size, "hidden_size must be divisible by num_heads"

        self.q_proj = MoE_Layer(hidden_size, hidden_size, num_experts, rank)
        self.k_proj = MoE_Layer(hidden_size, hidden_size, num_experts, rank)
        self.v_proj = MoE_Layer(hidden_size, hidden_size, num_experts, rank)
        self.o_proj = MoE_Layer(hidden_size, hidden_size, num_experts, rank)
        
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, query, key, value):
        q = self.q_proj(query)  # [batch, hidden]
        k = self.k_proj(key)
        v = self.v_proj(value)
        
        batch_size = q.size(0)
        q = q.view(batch_size, self.num_heads, self.head_dim)
        k = k.view(batch_size, self.num_heads, self.head_dim)
        v = v.view(batch_size, self.num_heads, self.head_dim)
        
        attn_scores = torch.einsum('bhd,bkd->bhk', q, k) / (self.head_dim ** 0.5)
        attn_weights = F.softmax(attn_scores, dim=-1)
        attn_weights = self.dropout(attn_weights)
        
        attn_output = torch.einsum('bhk,bhd->bhd', attn_weights, v)
        attn_output = attn_output.reshape(batch_size, self.hidden_size)
        
        output = self.o_proj(attn_output)
        return output, attn_weights

class CrossModalAttentionLayer(nn.Module):
    def __init__(self, hidden_size, num_heads, num_experts=4, rank=8, dropout=0.1):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        
        self.multihead_attn = CustomMultiheadAttention(hidden_size, num_heads, num_experts, rank, dropout)
        self.multihead_attn_layer_norm = nn.LayerNorm(hidden_size)
        
        self.gate = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.Sigmoid()
        )
        self.ffn = nn.Sequential(
            nn.Linear(hidden_size, 4*hidden_size),
            nn.GELU(),
            nn.Linear(4*hidden_size, hidden_size),
            nn.Dropout(dropout)
        )
        self.final_layer_norm = nn.LayerNorm(hidden_size)

    def forward(self, text_hidden, visual_hidden):
        # self
        attn_output, _ = self.multihead_attn(text_hidden, text_hidden, text_hidden)
        h_tilde = self.multihead_attn_layer_norm(attn_output + text_hidden)
        
        # cross
        cross_attn_output, _ = self.multihead_attn(text_hidden, visual_hidden, visual_hidden)
        h_hat = self.multihead_attn_layer_norm(cross_attn_output + text_hidden)
        
        # gating fusion
        gate = self.gate(h_hat)
        combined = gate * h_hat + (1 - gate) * h_tilde
        
        # ffn
        ffn_output = self.ffn(combined)
        fused_hidden = self.final_layer_norm(ffn_output + combined)
        return fused_hidden

class CrossModalFusion(nn.Module):
    def __init__(self, num_layers, hidden_size, num_heads, num_experts=4, rank=8, dropout=0.1):
        super().__init__()
        self.layers = nn.ModuleList([
            CrossModalAttentionLayer(hidden_size, num_heads, num_experts=4, rank=8, dropout=dropout)
            for _ in range(num_layers)
        ])
        self._gate_cache = []
        
    def forward(self, text_hidden, visual_hidden):
        self._gate_cache = []
        
        hid_len = min(text_hidden.size(-1), visual_hidden.size(-1))
        text_hidden = text_hidden[:hid_len]
        visual_hidden = visual_hidden[:hid_len]
        
        for layer in self.layers:
            # textual
            text_hidden = layer(text_hidden, visual_hidden)
            self.collect_gates(layer)
            
            # visual
            visual_hidden = layer(visual_hidden, text_hidden)
            self.collect_gates(layer)
        
        return torch.cat([text_hidden, visual_hidden], dim=-1)
    
    def collect_gates(self, layer):
        attn = layer.multihead_attn
        for proj in [attn.q_proj, attn.k_proj, attn.v_proj, attn.o_proj]:
            if proj.gate_weights is not None:
                self._gate_cache.append(proj.gate_weights.detach())
    
    def get_balance_loss(self):
        if len(self._gate_cache) == 0:
            return torch.tensor(0.0, device=next(self.parameters()).device)
        
        total_loss = 0.0
        for gate in self._gate_cache:
            mean_gate = gate.mean(dim=0)
            num_experts = gate.size(1)
            balance_loss = num_experts * torch.sum(mean_gate ** 2)
            total_loss += balance_loss
        
        return total_loss / len(self._gate_cache)


class SGAMoleTMPTModel(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.args = args
        
        # init encoder
        self.tmpt_textual_model = TextualModel(args)
        self.tmpt_visual_model = MoleVisualModel(args)
        
        for k, p in self.tmpt_visual_model.named_parameters():
            if "prompt" not in k and "pooler" not in k and "moe_adapter" not in k:
                p.requires_grad = False
        
        # fusion
        self.cross_modal_fusion = CrossModalFusion(
            num_layers=2,
            hidden_size=min(
                self.tmpt_textual_model.hidden_size,
                self.tmpt_visual_model.hidden_size
            ),
            num_heads=args.fusion_heads,
            num_experts=4,
            rank=16,
            dropout=args.fusion_dropout
        )

        # classifier
        self.classifier = nn.Linear(
            2*min(self.tmpt_textual_model.hidden_size, 
                self.tmpt_visual_model.hidden_size),
            args.label_size
        )

    def forward(self, input_data):
        textual_outputs = self.tmpt_textual_model(input_data)
        text_hidden = textual_outputs['last_hidden_state']  # [B, H]
        visual_outputs = self.tmpt_visual_model(input_data)
        visual_hidden = visual_outputs['last_hidden_state']  # [B, H]
        fused_features = self.cross_modal_fusion(text_hidden, visual_hidden)  # [B, 2*H]
        
        logits = self.classifier(fused_features)
        return logits


if __name__ == '__main__':
    class Args():
        label_size = 2
        linear_injection = -1
        prompt_dropout = 0.2
        visual_soft_tokens = 5
        visual_soft_prompt_dropout = 0.2
        # model config
        textual_transformer_tokenizer_name = 'model_state/vinai/bertweet-base'
        textual_transformer_name = 'model_state/vinai/bertweet-base'

        visual_transformer_tokenizer_name = 'model_state/google/vit-base-patch16-224'
        visual_transformer_name = 'model_state/google/vit-base-patch16-224'
        visual_num_experts = 4
        visual_lora_rank = 16
        visual_init_lora_weights = True
        visual_moe_layers = 2

        fusion_layers = 3
        fusion_heads = 8
        fusion_num_experts = 4
        fusion_rank = 8
        fusion_dropout = 0.1

    import torch
    args = Args()
    model = SGAMoleTMPTModel(args)
    
    # for name, param in model.named_parameters():
    #     if param.requires_grad:
    #         print(f"Name: {name}, Requires Grad: {param.requires_grad}")

    text_ids = torch.randint(low=0, high=64001, size=[16, 128], dtype=torch.long)
    text_masks = torch.ones(size=[16, 128], dtype=torch.long)
    text_loss_ids = torch.zeros(size=[16, 512], dtype=torch.long)
    text_loss_ids[:, 100] = 1
    image_tensor = torch.randn(size=[16, 3, 224, 224])
    input_data = {'input_ids': text_ids, 'attention_mask': text_masks, 'text_loss_ids': text_loss_ids, 'pixel_values': image_tensor}
    logits = model(input_data)
    print(f'logits.shape: {logits.shape}')
    
    visual_lb_loss = 0.0
    textual_lb_loss = 0.0
    fusion_lb_loss = 0.0
    if hasattr(model.tmpt_visual_model, 'get_moe_loss'):
        visual_lb_loss = model.tmpt_visual_model.get_moe_loss()
    if hasattr(model.tmpt_textual_model, 'get_moe_loss'):
        textual_lb_loss = model.tmpt_textual_model.get_moe_loss()
    if hasattr(model.cross_modal_fusion, 'get_balance_loss'):
        fusion_lb_loss = model.cross_modal_fusion.get_balance_loss()
    
    total_lb_loss = visual_lb_loss + textual_lb_loss + fusion_lb_loss
    print(f'visual_lb_loss: {visual_lb_loss}')
    print(f'textual_lb_loss: {textual_lb_loss}')
    print(f'fusion_lb_loss: {fusion_lb_loss}')
    print(f'total_lb_loss: {total_lb_loss}')