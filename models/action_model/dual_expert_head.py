"""Dual-expert flow-matching head.

Two structurally identical (but parameter-independent) DiT experts:
  - Action Expert:  input  = [state | noisy_action],   predicts action velocity (max_action_dim).
  - Tactile Expert: input  = [state | noisy_tactile],   predicts tactile velocity (tactile_pred_dim).

Both experts:
  - share the same MLLM condition (vl_embs_list, which already carries the current-frame
    tactile tokens) via layer-wise cross-attention,
  - share the same flow-matching time t,
  - exchange information at EVERY layer through bidirectional expert cross-attention.

The two experts do NOT share DiT / decoder / expert-cross-attn parameters. The lightweight
input encoders (state/action/tactile encoders, position embedding) are shared singletons.
"""

import torch
import torch.nn.functional as F
from torch import nn
from torch.distributions import Beta
from diffusers.models.attention import Attention

from .cross_attention_dit import DiT
from .action_model import ActionEncoder, MLP


class ExpertCrossAttentionBlock(nn.Module):
    """Cross-attention where the query is one expert's hidden and the key/value is the other's."""

    def __init__(self, dim, num_heads, head_dim, dropout=0.0):
        super().__init__()
        self.norm_q = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim)
        self.attn = Attention(
            query_dim=dim,
            cross_attention_dim=dim,
            heads=num_heads,
            dim_head=head_dim,
            dropout=dropout,
            bias=False,
            out_bias=True,
        )

    def forward(self, query, key_value):
        return self.attn(
            self.norm_q(query),
            encoder_hidden_states=self.norm_kv(key_value),
        )


class DualExpertFlowMatchingHead(nn.Module):
    def __init__(self, config, **kwargs):
        super().__init__()
        diffusion_model_cfg = config.diffusion_model_cfg
        self.config = config

        self.input_embedding_dim = diffusion_model_cfg["input_embedding_dim"]
        self.action_dim = config.max_action_dim
        self.action_horizon = config.chunk_size
        self.num_inference_timesteps = config.num_inference_timesteps
        self.num_timestep_buckets = config.num_timestep_buckets

        self.tactile_pred_dim = getattr(config, "tactile_pred_dim", 64)
        self.tactile_loss_weight = getattr(config, "tactile_loss_weight", 0.3)
        # Dual-expert head only makes sense when jointly predicting tactile.
        self.predict_tactile = getattr(config, "predict_tactile", True)

        # ===== Two structurally identical DiT experts (independent params) =====
        self.action_dit = DiT(**diffusion_model_cfg)
        self.tactile_dit = DiT(**diffusion_model_cfg)
        # Expose `.model` so upstream code that reads len(policy_head.model.transformer_blocks)
        # (e.g. encode_condition_action) keeps working unchanged.
        self.model = self.action_dit

        num_layers = len(self.action_dit.transformer_blocks)
        self.num_layers = num_layers

        # ===== Shared lightweight input encoders =====
        self.state_encoder = MLP(
            input_dim=config.max_state_dim,
            output_dim=self.input_embedding_dim,
        ) if config.max_state_dim else None

        self.action_encoder = ActionEncoder(
            action_dim=config.max_action_dim,
            hidden_size=self.input_embedding_dim,
        )
        self.tactile_encoder = ActionEncoder(
            action_dim=self.tactile_pred_dim,
            hidden_size=self.input_embedding_dim,
        )

        # ===== Independent output heads =====
        self.action_decoder = MLP(
            input_dim=self.input_embedding_dim,
            output_dim=self.action_dim,
        )
        self.tactile_decoder = MLP(
            input_dim=self.input_embedding_dim,
            output_dim=self.tactile_pred_dim,
        )

        # ===== Shared position embedding (both experts index 0..T-1) =====
        if config.add_pos_embed:
            self.position_embedding = nn.Embedding(config.max_seq_len, self.input_embedding_dim)
            nn.init.normal_(self.position_embedding.weight, mean=0.0, std=0.02)
        else:
            self.position_embedding = None

        # ===== Per-layer bidirectional expert cross-attention =====
        num_heads = diffusion_model_cfg["num_attention_heads"]
        head_dim = diffusion_model_cfg["attention_head_dim"]
        self.a2t_cross = nn.ModuleList([
            ExpertCrossAttentionBlock(self.input_embedding_dim, num_heads, head_dim)
            for _ in range(num_layers)
        ])
        self.t2a_cross = nn.ModuleList([
            ExpertCrossAttentionBlock(self.input_embedding_dim, num_heads, head_dim)
            for _ in range(num_layers)
        ])
        # Gates init to 0 -> at start the two experts are effectively independent.
        self.a2t_gate = nn.Parameter(torch.zeros(num_layers))
        self.t2a_gate = nn.Parameter(torch.zeros(num_layers))

        self.beta_dist = Beta(
            torch.tensor(config.noise_beta_alpha).to(torch.float32),
            torch.tensor(config.noise_beta_beta).to(torch.float32),
        )

    def sample_time(self, batch_size, device, dtype):
        sample = self.beta_dist.sample([batch_size]).to(device, dtype=dtype)
        return self.config.noise_s * (1 - sample)

    def _add_pos(self, features):
        if self.position_embedding is None:
            return features
        pos_ids = torch.arange(features.shape[1], dtype=torch.long, device=features.device)
        return features + self.position_embedding(pos_ids).unsqueeze(0)

    def _dit_block_step(self, dit, idx, hidden_states, vl_emb, temb):
        block = dit.transformer_blocks[idx]
        if idx % 2 == 1 and dit.config.interleave_self_attention:
            return block(
                hidden_states=hidden_states,
                attention_mask=None,
                encoder_hidden_states=None,
                encoder_attention_mask=None,
                temb=temb,
            )
        return block(
            hidden_states=hidden_states,
            encoder_hidden_states=vl_emb,
            temb=temb,
        )

    def _run_dual_stack(self, h_a, h_t, vl_embs_list, temb_a, temb_t):
        """Run both experts layer-by-layer with per-layer bidirectional cross-attention."""
        for i in range(self.num_layers):
            h_a_prev, h_t_prev = h_a, h_t

            h_a = self._dit_block_step(self.action_dit, i, h_a, vl_embs_list[i], temb_a)
            h_t = self._dit_block_step(self.tactile_dit, i, h_t, vl_embs_list[i], temb_t)

            # Bidirectional expert cross-attention; KV uses the other expert's pre-block state.
            h_a = h_a + self.a2t_gate[i] * self.a2t_cross[i](h_a, h_t_prev)
            h_t = h_t + self.t2a_gate[i] * self.t2a_cross[i](h_t, h_a_prev)

        h_a = self.action_dit.norm_out(h_a)
        h_t = self.tactile_dit.norm_out(h_t)
        return h_a, h_t

    def _build_inputs(self, state, noisy_action, noisy_tactile, t_discretized):
        state_features = self.state_encoder(state) if (self.state_encoder is not None and state is not None) else None

        action_features = self._add_pos(self.action_encoder(noisy_action, t_discretized))
        tactile_features = self._add_pos(self.tactile_encoder(noisy_tactile, t_discretized))

        if state_features is not None:
            h_a = torch.cat([state_features, action_features], dim=1)
            h_t = torch.cat([state_features, tactile_features], dim=1)
            state_len = 1
        else:
            h_a = action_features
            h_t = tactile_features
            state_len = 0
        return h_a, h_t, state_len

    def forward(self, vl_embs_list: list, actions: torch.Tensor, action_mask: torch.Tensor,
                state: torch.Tensor = None, target_tactile: torch.Tensor = None):
        if target_tactile is None:
            raise ValueError("DualExpertFlowMatchingHead requires target_tactile for the tactile expert.")

        device = actions.device

        # Shared flow-matching time.
        t = self.sample_time(actions.shape[0], device=device, dtype=actions.dtype)
        t = t[:, None, None]
        t_discretized = (t[:, 0, 0] * self.num_timestep_buckets).long()

        # Action expert noised trajectory.
        noise_a = torch.randn(actions.shape, device=device, dtype=actions.dtype)
        noisy_action = (1 - t) * noise_a + t * actions
        velocity_a = actions - noise_a

        # Tactile expert noised trajectory (same t).
        noise_t = torch.randn_like(target_tactile)
        noisy_tactile = (1 - t) * noise_t + t * target_tactile
        velocity_t = target_tactile - noise_t

        h_a, h_t, state_len = self._build_inputs(state, noisy_action, noisy_tactile, t_discretized)

        temb_a = self.action_dit.timestep_encoder(t_discretized)
        temb_t = self.tactile_dit.timestep_encoder(t_discretized)

        h_a, h_t = self._run_dual_stack(h_a, h_t, vl_embs_list, temb_a, temb_t)

        action_len = actions.shape[1]
        tac_len = target_tactile.shape[1]
        action_hidden = h_a[:, state_len:state_len + action_len]
        tactile_hidden = h_t[:, state_len:state_len + tac_len]

        pred_velocity_a = self.action_decoder(action_hidden)
        pred_velocity_t = self.tactile_decoder(tactile_hidden)

        action_loss = F.mse_loss(pred_velocity_a, velocity_a, reduction='none')
        action_loss = (action_loss * action_mask).sum() / action_mask.sum()

        tactile_loss = F.mse_loss(pred_velocity_t, velocity_t)
        return action_loss, tactile_loss

    @torch.no_grad()
    def predict_action_and_tactile(self, vl_embs_list: list, state: torch.Tensor = None):
        batch_size = vl_embs_list[0].shape[0]
        device = vl_embs_list[0].device
        dtype = vl_embs_list[0].dtype
        T = self.action_horizon

        actions = torch.randn(size=(batch_size, T, self.action_dim), dtype=dtype, device=device)
        tactiles = torch.randn(size=(batch_size, T, self.tactile_pred_dim), dtype=dtype, device=device)

        num_steps = self.num_inference_timesteps
        dt = 1.0 / num_steps

        for step in range(num_steps):
            t_cont = step / float(num_steps)
            t_discretized_int = int(t_cont * self.num_timestep_buckets)
            timesteps_tensor = torch.full(
                size=(batch_size,), fill_value=t_discretized_int, device=device, dtype=torch.long
            )

            h_a, h_t, state_len = self._build_inputs(state, actions, tactiles, timesteps_tensor)

            temb_a = self.action_dit.timestep_encoder(timesteps_tensor)
            temb_t = self.tactile_dit.timestep_encoder(timesteps_tensor)

            h_a, h_t = self._run_dual_stack(h_a, h_t, vl_embs_list, temb_a, temb_t)

            action_hidden = h_a[:, state_len:state_len + T]
            tactile_hidden = h_t[:, state_len:state_len + T]

            actions = actions + dt * self.action_decoder(action_hidden)
            tactiles = tactiles + dt * self.tactile_decoder(tactile_hidden)

        return actions, tactiles

    @torch.no_grad()
    def predict_action(self, vl_embs_list: list, state: torch.Tensor = None) -> torch.Tensor:
        actions, _ = self.predict_action_and_tactile(vl_embs_list, state)
        return actions

    @property
    def device(self):
        return next(iter(self.parameters())).device

    @property
    def dtype(self):
        return next(iter(self.parameters())).dtype
