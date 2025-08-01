import math
import inspect
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import Dropout
from transformers import AutoConfig, AutoModel

from transformers.modeling_outputs import BaseModelOutput

class MoEExpert(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, lora_rank=8, init_lora_weights=True):
        super().__init__()
        self.fc = nn.Linear(input_dim, hidden_dim, bias=True)
        # LoRA
        self.lora_A = nn.Parameter(torch.empty(hidden_dim, lora_rank))
        self.lora_B = nn.Parameter(torch.empty(lora_rank, output_dim))
        
        # init
        if init_lora_weights:
            nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
            nn.init.zeros_(self.lora_B)

    def forward(self, x):
        x = F.relu(self.fc(x))  # [B, input_dim] → [B, hidden_dim]
        x = x @ self.lora_A      # [B, hidden_dim] → [B, lora_rank]
        x = x @ self.lora_B      # [B, lora_rank] → [B, output_dim]
        return x

class MoEAdapter(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, num_experts=4, lora_rank=8, init_lora_weights=True):
        super(MoEAdapter, self).__init__()
        # experts list
        self.experts = nn.ModuleList([
            MoEExpert(input_dim, hidden_dim, output_dim, lora_rank, init_lora_weights) 
            for _ in range(num_experts)
        ])
        self.gate = nn.Linear(input_dim, num_experts, bias=True)
        self.threshold_fn = nn.Linear(input_dim, 1, bias=True)
        self.max_threshold = 1.0 / num_experts
        self.layer_loss = None

    def get_layer_loss(self, gate_logits: torch.Tensor, selected_experts: torch.Tensor) -> torch.Tensor:
        """
        balance loss
        """
        num_inputs = gate_logits.shape[0]
        num_experts = len(self.experts)
        expert_counts = torch.sum(selected_experts, dim=0)
        expert_fractions = expert_counts / num_inputs
        expert_probs = torch.sum(gate_logits, dim=0) / num_inputs
        layer_loss = num_experts * torch.sum(expert_fractions * expert_probs)
        return layer_loss

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, H = x.shape
        
        flattened = x.view(-1, H)
        
        # gate
        gate_logits = torch.softmax(self.gate(flattened), dim=-1)
        thresholds = torch.sigmoid(self.threshold_fn(flattened)) * self.max_threshold
        adapted_gate = gate_logits - thresholds
        selected = (adapted_gate >= 0).to(flattened.dtype)
        
        weights = adapted_gate * selected
        weights = weights / (torch.sum(weights, dim=-1, keepdim=True) + 1e-8)

        # expert
        expert_dim = self.experts[0](flattened).shape[-1]
        results = torch.zeros(B*T, expert_dim, dtype=x.dtype, device=x.device)
        
        for i, expert in enumerate(self.experts):
            idx = torch.where(selected[:, i] > 0)[0]
            if idx.numel() > 0:
                expert_out = expert(flattened[idx])
                results[idx] += weights[idx, i].unsqueeze(-1) * expert_out

        # loss
        if flattened.requires_grad:
            self.layer_loss = self.get_layer_loss(gate_logits, selected)
            
        return results.view(B, T, -1)

class MoETransformerLayer(nn.Module):
    def __init__(self, original_layer, input_dim, hidden_dim, output_dim, num_experts=4, lora_rank=8, init_lora_weights=True):
        super(MoETransformerLayer, self).__init__()
        self.original_layer = original_layer  # orginal Transformer
        self.moe_adapter = MoEAdapter(input_dim, hidden_dim, output_dim, num_experts, lora_rank, init_lora_weights)
        
        for param in original_layer.parameters():
            param.requires_grad = False

    def forward(self, x, layer_head_mask=None, output_attentions=False):
        # original Transformer
        outputs = self.original_layer(x, layer_head_mask, output_attentions)
        original_output = outputs[0]
        
        # MoEAdapter
        moe_output = self.moe_adapter(x)

        # sum
        combined_output = original_output + moe_output
        outputs = (combined_output,) + outputs[1:]
        return outputs

class MoEEncoder(nn.Module):
    def __init__(self, original_encoder, moe_layers):
        super().__init__()
        self.layer = original_encoder.layer
        self.moe_layer_indices = set(range(len(self.layer)-moe_layers, len(self.layer)))
        
    def forward(self, hidden_states, text_hidden=None, **kwargs):
        for idx, layer_module in enumerate(self.layer):
            if idx in self.moe_layer_indices and isinstance(layer_module, MoETransformerLayer):
                layer_outputs = layer_module(hidden_states, text_hidden, **kwargs)
            else:
                layer_outputs = layer_module(hidden_states, **kwargs)
            hidden_states = layer_outputs[0]
        return BaseModelOutput(last_hidden_state=hidden_states)

class MoleVisualModel(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.args = args
        self.config = AutoConfig.from_pretrained(args.visual_transformer_name)
        self.visual_plm = AutoModel.from_pretrained(args.visual_transformer_name, self.config)
        self.visual_soft_tokens = args.visual_soft_tokens
        self.hidden_size = self.config.hidden_size

        self.num_experts = getattr(args, 'visual_num_experts', 4)
        self.lora_rank = getattr(args, 'visual_lora_rank', 16)
        self.init_lora_weights = getattr(args, 'visual_init_lora_weights', True)
        self.moe_layers = getattr(args, 'visual_moe_layers', 0)

        self.soft_prompt_dropout = Dropout(args.visual_soft_prompt_dropout)

        val = math.sqrt(6. / float(self.hidden_size * 2))
        self.soft_prompt_embeds = nn.Parameter(torch.zeros(1, self.visual_soft_tokens, self.hidden_size))
        nn.init.uniform_(self.soft_prompt_embeds.data, -val, val)
        
        original_layers = self.visual_plm.encoder.layer
        total_layers = len(original_layers)
        start_layer = max(0, total_layers - self.moe_layers)

        # add MoE
        self.visual_plm.encoder.layer = nn.ModuleList([
            MoETransformerLayer(  # last M layer
                layer,
                self.hidden_size,
                self.hidden_size,
                self.hidden_size,
                self.num_experts,
                self.lora_rank,
                self.init_lora_weights
            ) if i >= start_layer else layer
            for i, layer in enumerate(original_layers)
        ])

    def incorporate_prompt(self, pixel_values):
        batch_size = pixel_values.shape[0]
        x = self.visual_plm.embeddings(pixel_values)
        x = torch.cat((
                x[:, :1, :],
                self.soft_prompt_dropout(self.soft_prompt_embeds.expand(batch_size, -1, -1)),
                x[:, 1:, :]
            ), dim=1)
        return x

    def train(self, mode=True):
        if mode:
            self.visual_plm.eval()
            
            for layer in self.visual_plm.encoder.layer:
                if hasattr(layer, 'moe_adapter'):
                    for param in layer.moe_adapter.parameters():
                        param.requires_grad = True
                    layer.moe_adapter.train()
            
            self.soft_prompt_dropout.train()
        else:
            for module in self.children():
                module.train(mode)

    def forward(self, input_data):
        embedding_output = self.incorporate_prompt(**{k: v for k, v in input_data.items() if k in inspect.signature(self.incorporate_prompt).parameters})
        
        encoder_outputs = self.visual_plm.encoder(
            embedding_output,
            output_attentions=input_data.get('output_attentions', None),
        )
        
        last_hidden_state = encoder_outputs['last_hidden_state']
        pooled_output = self.visual_plm.pooler(last_hidden_state)
        soft_hidden_state = self.visual_plm.layernorm(last_hidden_state)[:, 1:1+self.visual_soft_tokens, :]
        soft_hidden_state = torch.avg_pool1d(soft_hidden_state.transpose(1, 2), kernel_size=self.visual_soft_tokens).squeeze(-1)
        return {
            'last_hidden_state': soft_hidden_state,
            'pooler_output': pooled_output
        }
    
    def _get_moe_layers(self):
        return self.visual_plm.encoder.layer
    
    def get_moe_loss(self):
        moe_loss = 0.0
        for layer in self._get_moe_layers():
            if isinstance(layer, MoETransformerLayer) and layer.moe_adapter.layer_loss is not None:
                moe_loss += layer.moe_adapter.layer_loss
        return moe_loss


if __name__ == '__main__':
    class Args():
        visual_transformer_name = 'google/vit-base-patch16-224'
        visual_soft_tokens = 5
        visual_soft_prompt_dropout = 0.2
        visual_num_experts = 4
        visual_lora_rank = 16
        visual_init_lora_weights = True
        visual_moe_layers = 2

    args = Args()
    model = MoleVisualModel(args)
    # print(model)
    # for name, param in model.named_parameters():
    #     if param.requires_grad:
    #         print(name)
    # image_tensor = torch.randn(size=[16, 3, 224, 224])
    # input_data = {'pixel_values': image_tensor}
    # logits = model(input_data)
    
    image = torch.randn(2, 3, 224, 224)
    text_feature = torch.randn(2, model.config.hidden_size)
    logits = model({'pixel_values': image}, text_feature)
    
    print(f'logits.shape: {logits["last_hidden_state"].shape}')
    print(f'pooler_output.shape: {logits["pooler_output"].shape}')
    
    logits['last_hidden_state'].sum().backward()
    print("Text feature gradients:", text_feature.grad)
    
    visual_lb_loss = 0.0
    if hasattr(model, 'get_moe_loss'):
        visual_lb_loss = model.get_moe_loss()
    print(f'visual_lb_loss: {visual_lb_loss}')