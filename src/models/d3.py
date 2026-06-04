import torch
import torch.nn as nn
import numpy as np
from scipy.special import logit, expit
from scipy.optimize import minimize
from copy import deepcopy
from typing import Optional
from pytorch_lightning import LightningModule
from src.models.utils_dltmle import SinusoidalEncoder, solve_one_dimensional_submodel, solve_one_dimensional_submodel_regularized

torch.set_default_dtype(torch.double)


class D3(LightningModule):
    """
    D3-Net: A unified transformer that learns next-token prediction
    for all variables (A_t, L_t, Q_t) while maintaining iterative G-computation
    for counterfactual outcomes.
    """
    
    def __init__(self,
                 dim_static,
                 dim_dynamic,
                 projection_horizon,
                 dim_treatments=1,
                 dim_emb=16,
                 dim_emb_time=8,
                 dim_emb_type=8,
                 hidden_size=32,
                 num_layers=2,
                 nhead=8,
                 dropout=0.1,
                 learning_rate=1e-3,
                 alpha=1.0,  # weight for next-token prediction loss
                 alpha_L = None,
                 outcome_type='continuous',
                 sdr_transformation=True,
                 sdltmle_penalty = False,
                 beta = 0,
                 rho=0,  # polynomial decay exponent
                 # DQN-style target network support (optional; default off for backward compatibility)
                 use_target_network: bool = False,
                 target_polyak_tau: Optional[float] = None,
                 **kwargs):
        super().__init__()
        
        self.projection_horizon = projection_horizon
        self.tau = projection_horizon + 1
        self.learning_rate = learning_rate
        self.alpha = alpha
        self.alpha_L = alpha_L if alpha_L is not None else alpha # backward compatibility
        self.sdr_transformation = sdr_transformation
        self.sdltmle_penalty = sdltmle_penalty
        self.beta = beta
        # sdr_transformation and sdltmle_penalty are mutually exclusive
        assert not (sdr_transformation and sdltmle_penalty), "sdr_transformation and sdltmle_penalty cannot be True at the same time"
        # if sdltmle_penalty is True, beta must be non-negative
        assert not (sdltmle_penalty and beta < 0), "beta must be non-negative if sdltmle_penalty is True"
        self.outcome_type = outcome_type
        self.rho = rho
        self.q_logit_shift = 0.0

        # Target network configuration
        self.use_target_network = bool(use_target_network)
        self.target_polyak_tau = target_polyak_tau
        if self.use_target_network:
            assert self.target_polyak_tau is not None, "target_polyak_tau must be set when use_target_network=True"
            assert 0.0 < float(self.target_polyak_tau) <= 1.0, "target_polyak_tau must be in (0, 1]"
        self.target_network = None  # created after module construction

        # Embeddings for all variable types
        self.emb_W = nn.Linear(dim_static, dim_emb)
        self.emb_L = nn.Linear(dim_dynamic, dim_emb)
        self.emb_A = nn.Linear(dim_treatments, dim_emb)
        self.emb_Q = nn.Linear(1, dim_emb)  # For outcome values
        
        # Temporal and type embeddings
        self.emb_time = nn.Sequential(
            SinusoidalEncoder(dim=dim_emb_time),
            nn.Linear(dim_emb_time, dim_emb_time)
        )
        # Type embeddings: [W, L, A, Q]
        self.emb_type = nn.Parameter(torch.randn(4, dim_emb_type), requires_grad=True)
        
        # Transformer
        d_model = dim_emb + dim_emb_time + dim_emb_type
        self.transformer_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=hidden_size,
            dropout=dropout,
            activation='relu',
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(self.transformer_layer, num_layers=num_layers)
        
        def _make_two_layer_head(input_dim, output_dim, apply_sigmoid=False):
            layers = [
                nn.Linear(input_dim, input_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(input_dim, output_dim),
            ]
            if apply_sigmoid:
                layers.append(nn.Sigmoid())
            return nn.Sequential(*layers)

        # Next-token prediction heads
        self.head_A = _make_two_layer_head(d_model, 1, apply_sigmoid=True)  # Treatment/G prediction
        
        # Enhanced covariate prediction head with higher capacity
        self.head_L = nn.Sequential(
            nn.Linear(d_model,  hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, dim_dynamic)
        )
            
        # Q models for LTMLE
        self.logit_Q = _make_two_layer_head(d_model, 1)
            
        # Epsilon parameter for LTMLE
        if self.sdltmle_penalty:
            self.eps = nn.Parameter(torch.zeros(projection_horizon+1), requires_grad=True)
        else:
            self.eps = nn.Parameter(torch.zeros(projection_horizon+1), requires_grad=False)
        
        
        # Initialize the target network (frozen copy) if requested.
        if self.use_target_network:
            self._init_target_network()

    def set_q_logit_shift(self, shift: float):
        """Apply a post-training logit shift to the learned Q outputs."""
        self.q_logit_shift = float(shift)

    def _shift_q_logit(self, logit_Q):
        shift = float(getattr(self, "q_logit_shift", 0.0))
        if shift == 0.0:
            return logit_Q
        return logit_Q + shift

    def _init_target_network(self):
        """
        Create a frozen copy of the current network to be used for stable regression targets.
        We keep it as a submodule so it follows device moves with the LightningModule.
        """
        target = deepcopy(self)
        # Ensure the target doesn't recursively create/hold its own target.
        target.use_target_network = False
        target.target_network = None
        # Freeze
        target.eval()
        for p in target.parameters():
            p.requires_grad_(False)
        self.target_network = target
        # Start synced (one-time hard copy at init; no periodic hard-update mode).
        self.target_network.load_state_dict(self._online_state_dict_for_target(), strict=True)

    def _online_state_dict_for_target(self):
        """
        Extract this module's online weights/buffers, excluding any nested `target_network.*` keys.
        """
        return {k: v for k, v in self.state_dict().items() if not k.startswith("target_network.")}

    def _soft_update_target_network(self, tau: float):
        """Polyak update: target = (1-tau)*target + tau*online."""
        if self.target_network is None:
            return
        tau = float(tau)
        online_params = {n: p for n, p in self.named_parameters() if not n.startswith("target_network.")}
        with torch.no_grad():
            for name, tparam in self.target_network.named_parameters():
                oparam = online_params.get(name, None)
                if oparam is None:
                    continue
                tparam.data.lerp_(oparam.data, tau)

    
    def _get_attention_mask(self, seq_len, device):
        if hasattr(self, '_attention_mask') and hasattr(self, '_attention_mask_seq_len'):
            if self._attention_mask_seq_len == seq_len:
                return self._attention_mask

        # input nodes = [W[0:1], L[0:tau], A[0:tau]]
        # DGP at t: L[t] > A[t]

        I = torch.triu(torch.full((seq_len, seq_len), True), diagonal=1) # attention < t
        J = torch.triu(torch.full((seq_len, seq_len), True), diagonal=0) # attention <= t

        # [0, 1, 1]
        # [0, I, J]
        # [0, I, I]

        mask = torch.full((seq_len * 2 + 1, seq_len * 2 + 1), True)
        mask[:, 0] = False

        for i in range(2):
            for j in range(2):
                mask[(i*seq_len+1):((i+1)*seq_len+1), (j*seq_len+1):((j+1)*seq_len+1)] = I if i >= j else J
        
        self._attention_mask = mask.to(device)
        self._attention_mask_seq_len = seq_len

        return self._attention_mask
    
    def _set_deterministic_Q(self, Q_l, Q_l_star, Q_a, Q_a_star, Y):
        """Set deterministic Q values based on outcome type"""
        n = Y.shape[0]
        tau = self.projection_horizon + 1

        T0 = torch.zeros((n, tau + 1, 1), device=Y.device)
        T0[:, 0] = 1
        
        if self.outcome_type == 'binary' or self.outcome_type == 'continuous':
            Q_a[:, -1] = Y[:, -1]
            Q_a_star[:, -1] = Y[:, -1]
            Q_l = torch.where(T0 == 0, Q_l, Q_a[:, 0].mean())
            Q_l_star = torch.where(T0 == 0, Q_l_star, Q_a_star[:, 0].mean())
            
            return Q_l, Q_l_star, Q_a, Q_a_star
        else:
            raise ValueError(f"Invalid outcome type: {self.outcome_type}")
    
    def forward(self, W, L, A, Y, a=None):
        """
        Forward pass with next-token prediction and counterfactual learning
        
        Args:
            W: Static covariates [batch_size, dim_static]
            L: Dynamic covariates [batch_size, seq_len, dim_dynamic]
            A: Treatments [batch_size, seq_len, 1]
            Y: Outcomes [batch_size, seq_len, 1]
            a: Counterfactual treatment sequence [batch_size, tau, 1]
        """
        batch_size, seq_len = L.shape[0], L.shape[1]
        device = L.device

        # Handle counterfactual sequence
        cf_seq = a.clone()
        assert cf_seq.shape[1] == self.tau, f"Counterfactual sequence length {a.shape[1]} must match factual sequence length {self.tau}"
        a = A.clone()
        a[:, -cf_seq.shape[1]:,:] = cf_seq
        
        # === Next-token prediction phase ===
        # Embed all variables
        z_W = self.emb_W(W).unsqueeze(1)  # [batch_size, 1, dim_emb]
        z_L = self.emb_L(L)  # [batch_size, seq_len, dim_emb]
        z_A = self.emb_A(A.double())  # [batch_size, seq_len, dim_emb]
        z_a = self.emb_A(a.double())  # [batch_size, seq_len, dim_emb]
        
        # Add temporal embeddings
        T_W = self.emb_time(torch.tensor([-1]).double()).repeat(batch_size, 1, 1)
        T = self.emb_time(torch.arange(seq_len).double()).repeat(batch_size, 1, 1)
        
        # Add type embeddings
        type_W = self.emb_type[0].expand(batch_size, 1, -1)
        type_L = self.emb_type[1].expand(batch_size, seq_len, -1)
        type_A = self.emb_type[2].expand(batch_size, seq_len, -1)
        
        # Combine embeddings
        z_W = torch.cat([z_W, T_W, type_W], dim=-1)
        z_L = torch.cat([z_L, T, type_L], dim=-1)
        z_A = torch.cat([z_A, T, type_A], dim=-1)
        z_a = torch.cat([z_a, T, type_A], dim=-1)
        
        # Apply transformer with causal mask
        mask = self._get_attention_mask(seq_len, device)
        x = torch.cat([z_W, z_L, z_A], axis=1) # shape: (batch_size, 1+2*seq_len, dim_emb+dim_emb_time+dim_emb_type)
        x = self.transformer(x, mask=mask)
        
        # Extract the forecast window tokens
        start_idx = seq_len - self.tau
        z_L_forecast = x[:, 1+start_idx:1+seq_len, :]  # L[seq_len-tau:seq_len]
        z_A_forecast = x[:, 1+seq_len+start_idx:1+2*seq_len, :]  # A[seq_len-tau:seq_len]
        
        # Stack L and A forecast tokens: [L_forecast, A_forecast]
        z_forecast = torch.stack([z_L_forecast, z_A_forecast], dim=1)  # (batch_size, 2, tau, features)
        z_L_t, z_A_t = z_forecast[:, 0], z_forecast[:, 1]  # Split back to L and A
        
        pred_A = self.head_A(z_L_t)
        pred_L = self.head_L(z_A_t)
        
        # Q models
        # if self.outcome_type == 'binary':
        logit_Q_l = torch.zeros(batch_size, self.tau + 1, 1, device=device)
        logit_Q_l[:, 1:] = self.logit_Q(z_A_t)
        logit_Q_l = self._shift_q_logit(logit_Q_l)
        
        # Add epsilon
        if hasattr(self, 'eps'):
            eps = self.eps.view(1, self.tau, 1).repeat(batch_size, 1, 1)
        else:
            eps = self.eps_scalar.view(1, 1, 1).repeat(batch_size, self.tau, 1)
        
        logit_Q_l_star = torch.zeros(batch_size, self.tau + 1, 1, device=device)
        logit_Q_l_star[:, 1:] = logit_Q_l[:, 1:] + eps
        
        Q_l = torch.sigmoid(logit_Q_l)
        Q_l_star = torch.sigmoid(logit_Q_l_star)
        
        # === Counterfactual Q learning ===
        z_H_t_a_t = torch.zeros(batch_size, self.tau, z_A_t.shape[-1], device=device)
        for t_idx in range(self.tau):
            # Create mixed treatment sequence: factual past + counterfactual future
            z_A_mixed = z_A.clone()
            cf_start_idx = start_idx + t_idx  # Absolute time index in full sequence
            z_A_mixed[:, cf_start_idx:, :] = z_a[:, cf_start_idx:, :]  # Replace from time t onwards with counterfactual
            
            # Construct transformer input with causally consistent treatment sequence
            x_t = torch.cat([z_W, z_L, z_A_mixed], axis=1)
            
            # Process through transformer
            x_t = self.transformer(x_t, mask=mask)
            
            # Extract the treatment token for time t from the forecast window
            z_a_t = x_t[:, 1+seq_len+start_idx+t_idx:1+seq_len+start_idx+t_idx+1, :]  # Single time step
            
            z_H_t_a_t[:, t_idx:t_idx+1, :] = z_a_t
        
        # if self.outcome_type == 'binary':
        logit_Q_a = torch.zeros(batch_size, self.tau + 1, 1, device=A.device)
        logit_Q_a[:, :-1] = self.logit_Q(z_H_t_a_t).detach() # block back propagation
        logit_Q_a = self._shift_q_logit(logit_Q_a)
        
        logit_Q_a_star = torch.zeros(batch_size, self.tau + 1, 1, device=A.device)
        logit_Q_a_star[:, :-1] = logit_Q_a[:, :-1] + eps.detach()
        
        Q_a = torch.sigmoid(logit_Q_a)
        Q_a_star = torch.sigmoid(logit_Q_a_star)
        
        # Set deterministic Q values
        Q_l, Q_l_star, Q_a, Q_a_star = self._set_deterministic_Q(Q_l, Q_l_star, Q_a, Q_a_star, Y)
        
        # IPW computation
        A_forecast = A[:, start_idx:, :]
        J = (A_forecast == cf_seq) / (pred_A * A_forecast + (1 - pred_A) * (1 - A_forecast)).detach()
        g = torch.ones(batch_size, self.tau + 1, 1, device=device)
        g[:, 1:] = J.cumprod(dim=1)
        g = torch.clip(g, 0, 100)
        
        # Influence curve
        IC = (g * (Q_a_star - Q_l_star)).sum(dim=1)
        
        # SDR Transformation
        Q_a_orig = Q_a.clone()
        if self.sdr_transformation:
            ic_t = torch.zeros_like(Q_a, device=device)
            for t in range(Q_a.shape[1]-1):
                g_s = J[:, t:].cumprod(dim=1)
                g_s = torch.clip(g_s, 0, 20) # NOTE: clip g_s
                # ic_s = (g_s * (Q_a[:, t+1:].detach() - Q_l[:, t+1:].detach())).sum(dim=1)
                ic_s = (g_s * (Q_a[:, t+1:] - Q_l[:, t+1:])).sum(dim=1)
                ic_t[:, t] = ic_s
            
            # # Apply momentum-weighted SDR correction
            # Q_a = Q_a + self.sdr_momentum_weight * ic_t
            Q_a = Q_a + ic_t.detach()

        return {
            'Q_l': Q_l,
            'Q_l_star': Q_l_star,
            'Q_a': Q_a,
            'Q_a_star': Q_a_star,
            'pred_A': pred_A,
            'pred_L': pred_L, 
            'g': g,
            'J': J,
            'IC': IC,
            'Q_a_orig': Q_a_orig,
        }
    
    def loss(self, S_hat, S, S_hat_target=None):
        """Compute combined loss: next-token prediction + LTMLE losses"""
        Q_l, Q_l_star, pred_A, pred_L, g, J, IC = (
            S_hat['Q_l'],
            S_hat['Q_l_star'],
            S_hat['pred_A'],
            S_hat['pred_L'],
            S_hat['g'],
            S_hat['J'],
            S_hat['IC'],
        )

        # Use target network Q-values for the regression target if provided.
        if S_hat_target is not None:
            Q_a = S_hat_target['Q_a'].detach()
            Q_a_star = S_hat_target['Q_a_star'].detach()
        else:
            Q_a = S_hat['Q_a']
            Q_a_star = S_hat['Q_a_star']
        W, L, A, Y, a = S["W"], S["L"], S["A"], S["Y"], S["a"]
        A_forecast = A[:,A.shape[1]-pred_A.shape[1]:,:]
        L_forecast = L[:, L.shape[1]-pred_A.shape[1]:, :]

        Q_a = torch.clip(Q_a, 0.001, 0.999)
        
        
        # Next-token prediction losses
        loss_A = nn.BCELoss()(pred_A, A_forecast)
        loss_L = nn.MSELoss()(pred_L, L_forecast) # aligns with forecast window tokens

        if self.outcome_type == 'binary':
            H = nn.BCELoss(reduction='none')
            # Apply temporal weights to Q-function loss
            q_losses = H(Q_l[:, 1:], Q_a[:, 1:])  # Shape: (batch_size, tau, 1)
            
            # # Expand temporal weights to match q_losses shape
            # temporal_weights_expanded = self.temporal_weights.view(1, -1, 1).expand_as(q_losses)
            
            # Apply temporal weighting and compute loss
            # weighted_q_losses = q_losses * temporal_weights_expanded
            # loss_Q = weighted_q_losses.sum(dim=1).mean()
            loss_Q = q_losses.sum(dim=1).mean()
            loss_Q_last = H(Q_l_star[:, -1], Q_a_star[:, -1]).mean()
        elif self.outcome_type == 'continuous':
            H = nn.MSELoss(reduction='none')
            loss_Q = H(Q_l[:, 1:], Q_a[:, 1:]).sum(dim=1).mean()
            loss_Q_last = H(Q_l_star[:, -1], Q_a_star[:, -1]).mean()
        else:
            raise ValueError(f"Invalid outcome type: {self.outcome_type}")

        # Combined loss
        total_loss = loss_Q + self.alpha * loss_A + self.alpha_L * loss_L

        # SDLTMLE penalty, mimicking DeepACE-style
        loss_Q_star = 0
        if self.sdltmle_penalty:
            for t in range(Q_a.shape[1] - 1):
                g_s = J[:, t:].cumprod(dim=1)
                g_s = torch.clip(g_s, 0, 100)
                loss_Q_star += (g_s * H(Q_l_star[:, t+1:], Q_a_star[:, t+1:])).sum(dim=1).mean()

            total_loss += self.beta * loss_Q_star

        return {
            'L': total_loss,
            'loss_Q': loss_Q,
            'loss_A': loss_A,
            'loss_L': loss_L,
            'loss_Q_star': loss_Q_star,
            'loss_Q_last': loss_Q_last,
            'PnIC': IC.mean(),
            'PnIC2': (IC ** 2).mean()
        }
    
    def training_step(self, batch, batch_idx):
        # # Update SDR momentum weight based on global step
        # self.update_sdr_momentum_weight(self.global_step)
        
        # # Update temporal Q-function weights based on global step
        # self.update_temporal_weights(self.global_step)
        
        S_hat = self(**batch)
        S_hat_target = None
        if self.use_target_network and (self.target_network is not None):
            with torch.no_grad():
                S_hat_target = self.target_network(**batch)
        loss = self.loss(S_hat, batch, S_hat_target=S_hat_target)
        
        for k, v in loss.items():
            self.log(f"train/{k}", v, on_step=False, on_epoch=True, prog_bar=False, logger=(self.logger is not None))
        
        # Log current learning rate for TensorBoard monitoring
        current_lr = self.optimizers().param_groups[0]['lr']
        self.log("train/learning_rate", current_lr, on_step=True, on_epoch=True, prog_bar=False, logger=(self.logger is not None))
        
        # # Log current SDR momentum weight for monitoring
        # self.log("train/sdr_momentum_weight", self.sdr_momentum_weight, on_step=True, on_epoch=False, prog_bar=False, logger=True)
        
        # # Log temporal weights for monitoring
        # self.log("train/temporal_weights_sum", self.temporal_weights.sum(), on_step=True, on_epoch=False, prog_bar=False, logger=True)
        
        return loss['L']

    def on_train_batch_end(self, outputs, batch, batch_idx):
        # Called after the optimizer step; good place to update the target network.
        if self.use_target_network and self.target_network is not None:
            self._soft_update_target_network(self.target_polyak_tau)
    
    def validation_step(self, batch, batch_idx):
        outputs = self(**batch)
        losses = self.loss(outputs, batch)
        
        for k, v in losses.items():
            self.log(f"val/{k}", v, on_step=False, on_epoch=True, prog_bar=False, logger=(self.logger is not None))
    
    def test_step(self, batch, batch_idx):
        outputs = self(**batch)
        losses = self.loss(outputs, batch)
        
        for k, v in losses.items():
            self.log(f"test/{k}", v, on_step=False, on_epoch=True, prog_bar=False, logger=(self.logger is not None))
        
        return losses['L']
    
    def predict_step(self, batch, batch_idx):
        outputs = self(**batch)
        outputs["loss"] = self.loss(outputs, batch)
        return outputs
    
    def configure_optimizers(self):
        # Exclude target-network params from the optimizer to avoid wasted optimizer state.
        params = [p for n, p in self.named_parameters() if (not n.startswith("target_network.")) and p.requires_grad]
        optimizer = torch.optim.Adam(params, lr=self.learning_rate)
        
        # Polynomial decay scheduler: lr = initial_lr / (1+t)^rho
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer, 
            lr_lambda=lambda epoch: 1.0 / ((1 + epoch) ** self.rho)
        )
        
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "epoch",
                "frequency": 1,
            }
        }
    
    def solve_canonical_gradient(self, trainer, loader, tau, lambda_reg=5e-3):
        """Solve canonical gradient for LTMLE"""
        eps = torch.zeros(tau+1)
        
        preds = trainer.predict(self, loader)
        
        y_hat = np.concatenate([x["Q_l"].cpu() for x in preds], axis=0)[:,:,0]
        if self.sdr_transformation:
            y = np.concatenate([x["Q_a_orig"].cpu() for x in preds], axis=0)[:,:,0]
        else:
            y = np.concatenate([x["Q_a"].cpu() for x in preds], axis=0)[:,:,0]

        g = np.concatenate([x["g"].cpu() for x in preds], axis=0)[:,:,0]
        
        for t in reversed(range(tau)):
            eps[t] = solve_one_dimensional_submodel_regularized(
                y_hat[:,t+1], 
                expit(logit(y[:,t+1]) + float(eps[t+1])), 
                g[:,t+1],
                lmbda = lambda_reg
            )
        
        print('eps: ', eps)
        self.eps = torch.nn.Parameter(eps[:-1], requires_grad=False)

    
    def get_estimates_from_prediction(self, pred, loader, verbose=True, use_key="Q_a_star", clip_Q_a=False):
        """Get causal effect estimates from predictions"""
        Q_l_star = torch.cat([x["Q_l_star"] for x in pred], axis=0).cpu().detach().numpy().squeeze()
        Q_a_extracted = torch.cat([x[use_key] for x in pred], axis=0).cpu().detach().numpy().squeeze()
        if clip_Q_a:
            Q_a_extracted = np.clip(Q_a_extracted, 0, 1)
        IC = torch.cat([x["IC"] for x in pred], axis=0).cpu().detach().numpy().squeeze()
        
        PnIC = IC.mean()
        PnIC2 = (IC ** 2).mean()
        EIC = np.abs(PnIC / PnIC2 ** 0.5)
        
        Y = torch.cat([x["Y"] for x in loader], axis=0).detach().numpy()[:,:,0]
        
        est = Q_a_extracted[:, 0].mean()
        se = np.sqrt((IC ** 2).mean() / IC.shape[0])
        
        if verbose:
            print("est: ", est)
            print("CI: ", est - 1.96 * se, est + 1.96 * se)
            print("se: ", se)
            print("E_n[IC] = {}".format(PnIC))
            print("PnIC/√PnIC2 = {}".format(EIC))
            print("Q_l_star", (Q_l_star).sum(axis=0)/Q_l_star.shape[0])
            print(use_key, (Q_a_extracted).sum(axis=0)/Q_a_extracted.shape[0])
        
        return est, se, PnIC, EIC
    
