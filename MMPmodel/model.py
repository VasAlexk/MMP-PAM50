from dataclasses import dataclass, asdict
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ModelConfig:
    # Input dims — placeholders only: always overridden at construction time
    # with the actual dataset dims (see dims["genomics_dim"] / ["image_dim"] /
    # ["clinical_dim"] in train_ablation.py / training.py).
    genomics_dim: int = 741    # actual post-selection count (GENOMICS_TOP_K_GENES=1000 is
                               # only an upper bound before correlation-redundancy pruning;
                               # GENOMICS_MUST_KEEP_PAM50_PANEL=False, no forced panel genes)
    image_dim: int = 1024      # matches --default_image_dim in the prep scripts
    clinical_dim: int = 114    # curated PATIENT_CLINICAL_COLS + IHC_COLS/IHC_NUMERIC_COLS
                               # (load_patient_clinical_features path, not --clinical_dir)

    # Core dims
    encoder_hidden_dim: int = 256
    # Override just the clinical encoder's hidden dim (capacity experiment) —
    # None falls back to encoder_hidden_dim, same as genomics/image use.
    clinical_encoder_hidden_dim: Optional[int] = None
    projection_dim: int = 192
    fusion_hidden_dim: int = 256
    num_classes: int = 5
    dropout: float = 0.30

    # MMP tokenization / projection
    num_modality_tokens: int = 8
    num_agg_tokens: int = 8
    projection_num_heads: int = 4
    fusion_num_heads: int = 4
    token_mlp_hidden_dim: int = 512
    image_aggregation: str = "attention"  # "attention" | "mean"

    # Optional self-attention among tiles (TransMIL-style instance correlation)
    # inside TileToFixedTokens, applied before the perceiver cross-attention.
    # 0 = disabled (original behaviour, tiles never attend to each other).
    tile_self_attn_layers: int = 0

    # Missing-modality robustness
    modality_dropout_prob: float = 0.30
    # Per-modality overrides — None falls back to modality_dropout_prob.
    # Set genomics higher / image lower to force the fusion pathway to
    # actually rely on image more often during training, instead of always
    # having the (easier) genomics signal available to lean on.
    genomics_dropout_prob: Optional[float] = None
    image_dropout_prob: Optional[float] = None
    clinical_dropout_prob: Optional[float] = None
    use_modality_type_embeddings: bool = True

    # Ablation controls
    # projection_type: "none" | "linear" | "cross_attention"
    #   "none"            → Dropout only (missing modalities replaced with zeros)
    #   "linear"          → Dropout + single linear projection (LP)
    #   "cross_attention" → Full MMP (Dropout + CA projection)
    projection_type: str = "cross_attention"
    use_align_loss: bool = True   # set False to disable alignment loss
    # True: align targets = tokens of the real input (natural mask).
    # False: legacy behaviour — targets = tokens of the zero-filled dropped input.
    align_to_natural: bool = True

    # Loss weights
    cls_loss_weight: float = 1.0
    align_loss_weight: float = 0.10
    aux_loss_weight: float = 0.0    # per-modality auxiliary classification loss; 0 = disabled
    focal_gamma: float = 0.0        # 0 = standard CE; 2.0 = focal loss
    label_smoothing: float = 0.0    # 0.1 recommended for LumA/LumB boundary

    # Training
    lr: float = 1e-4
    weight_decay: float = 1e-4
    batch_size: int = 32
    num_epochs: int = 50
    grad_clip: float = 1.0
    early_stopping_patience: int = 10
    num_workers: int = 4
    amp: bool = True
    scheduler_power: float = 0.9
    warmup_ratio: float = 1e-3
    warmup_epochs: float = 0.1

    # Optional class weights (auto-computed from labels if None and compute_class_weights=True)
    class_weights: Optional[List[float]] = None

    # Training extras
    accumulation_steps: int = 1       # gradient accumulation
    log_dir: str = "logs"             # file logging directory
    use_wandb: bool = False           # set True to enable wandb logging


class MLPBlock(nn.Module):
    def __init__(self, input_dim: int, output_dim: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, output_dim),
            nn.LayerNorm(output_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(output_dim, output_dim),
            nn.LayerNorm(output_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class CrossAttentionBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int, dropout: float):
        super().__init__()
        self.attn = nn.MultiheadAttention(
            embed_dim=dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm1 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 4, dim),
            nn.Dropout(dropout),
        )
        self.norm2 = nn.LayerNorm(dim)

    def forward(
        self,
        query: torch.Tensor,
        key_value: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        attn_out, _ = self.attn(
            query=query,
            key=key_value,
            value=key_value,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )
        x = self.norm1(query + attn_out)
        x = self.norm2(x + self.ffn(x))
        return x


class ProjectionHead(nn.Module):
    def __init__(self, input_dim: int, proj_dim: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, proj_dim),
            nn.LayerNorm(proj_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(proj_dim, proj_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class VectorToTokens(nn.Module):
    def __init__(self, input_dim: int, num_tokens: int, token_dim: int, dropout: float):
        super().__init__()
        self.num_tokens = num_tokens
        self.token_dim = token_dim
        self.net = nn.Sequential(
            nn.Linear(input_dim, num_tokens * token_dim),
            nn.LayerNorm(num_tokens * token_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(num_tokens * token_dim, num_tokens * token_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b = x.shape[0]
        x = self.net(x)
        return x.view(b, self.num_tokens, self.token_dim)


class TokenSetProjector(nn.Module):
    def __init__(self, input_dim: int, token_dim: int, dropout: float):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(input_dim, token_dim),
            nn.LayerNorm(token_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(token_dim, token_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)


class TileToFixedTokens(nn.Module):
    def __init__(
        self,
        input_dim: int,
        token_dim: int,
        num_tokens: int,
        num_heads: int,
        dropout: float,
        self_attn_layers: int = 0,
    ):
        super().__init__()
        self.token_proj = TokenSetProjector(input_dim, token_dim, dropout)
        self.queries = nn.Parameter(torch.randn(1, num_tokens, token_dim) * 0.02)
        self.cross_attn = CrossAttentionBlock(token_dim, num_heads, dropout)

        # Optional tile-tile self-attention (TransMIL-style instance
        # correlation) before the tiles are summarised by the learnable
        # queries. Disabled (None) when self_attn_layers == 0, which
        # reproduces the original perceiver-only behaviour exactly.
        self.self_attn = None
        if self_attn_layers > 0:
            self_attn_layer = nn.TransformerEncoderLayer(
                d_model=token_dim,
                nhead=num_heads,
                dim_feedforward=token_dim * 4,
                dropout=dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.self_attn = nn.TransformerEncoder(self_attn_layer, num_layers=self_attn_layers)

    def forward(
        self,
        tiles: torch.Tensor,
        tile_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # tiles: [B, N, D]
        tiles = self.token_proj(tiles)
        key_padding_mask = None
        if tile_mask is not None:
            key_padding_mask = ~(tile_mask.bool())
        if self.self_attn is not None:
            tiles = self.self_attn(tiles, src_key_padding_mask=key_padding_mask)
        b = tiles.shape[0]
        q = self.queries.expand(b, -1, -1)
        tokens = self.cross_attn(q, tiles, key_padding_mask=key_padding_mask)
        return tokens


class AttentionPooling(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        hidden = max(dim // 2, 1)
        self.attn = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        logits = self.attn(x).squeeze(-1)
        if mask is not None:
            logits = logits.masked_fill(~mask.bool(), -1e4)
        weights = torch.softmax(logits, dim=1)
        if mask is not None:
            weights = weights * mask.float()
            weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(1e-6)
        return (weights.unsqueeze(-1) * x).sum(dim=1)


class GenomicsEncoder(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, dropout: float):
        super().__init__()
        self.backbone = MLPBlock(input_dim, hidden_dim, dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)


class ClinicalEncoder(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, dropout: float):
        super().__init__()
        self.backbone = MLPBlock(input_dim, hidden_dim, dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)


class ImageEncoder(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        dropout: float,
        aggregation: str = "attention",
    ):
        super().__init__()
        assert aggregation in {"attention", "mean"}
        self.aggregation = aggregation
        self.pool = AttentionPooling(input_dim) if aggregation == "attention" else None
        self.backbone = MLPBlock(input_dim, hidden_dim, dropout)

    def _masked_mean(self, x: torch.Tensor, mask: Optional[torch.Tensor]) -> torch.Tensor:
        if mask is None:
            return x.mean(dim=1)
        w = mask.float().unsqueeze(-1)
        return (x * w).sum(dim=1) / w.sum(dim=1).clamp_min(1.0)

    def forward(self, x: torch.Tensor, image_tile_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        if x.dim() == 3:
            if self.aggregation == "attention":
                x = self.pool(x, image_tile_mask)
            else:
                x = self._masked_mean(x, image_tile_mask)
        return self.backbone(x)


class ModalityAggregator(nn.Module):
    """
    Shared module that compresses each modality's token sequence into a small
    set of aggregated summary tokens via cross-attention queries.

    A single instance is shared across all projection paths, so the aggregation
    runs exactly once per forward pass instead of redundantly inside each
    per-target Projector.  The resulting tokens are:
      * fed into every Projector to compute inter-modality relationships
      * returned in the model's forward output for cosine-similarity analysis
    """
    def __init__(
        self,
        token_dim: int,
        num_modalities: int,
        num_agg_tokens: int,
        num_heads: int,
        dropout: float,
    ):
        super().__init__()
        self.num_modalities = num_modalities
        self.agg_queries = nn.Parameter(
            torch.randn(num_modalities, num_agg_tokens, token_dim) * 0.02
        )
        self.cross_attn = CrossAttentionBlock(token_dim, num_heads, dropout)

    def forward(
        self,
        modality_tokens: torch.Tensor,  # [B, M, N, D]
        available_mask: torch.Tensor,   # [B, M]
    ) -> torch.Tensor:                  # [B, M, K, D]
        b, m, _, _ = modality_tokens.shape
        # Expand learnable queries to batch; clone so in-place writes are safe
        agg = self.agg_queries.unsqueeze(0).expand(b, -1, -1, -1).clone()
        for j in range(m):
            avail_rows = available_mask[:, j].bool()
            if avail_rows.any():
                agg[avail_rows, j] = self.cross_attn(
                    agg[avail_rows, j],
                    modality_tokens[avail_rows, j],
                )
        return agg  # for missing modalities, base learnable queries are kept as-is


class LinearProjector(nn.Module):
    """
    Ablation variant: single linear layer projection (LP).
    Concatenates available source tokens and applies one linear layer —
    no cross-attention, no aggregation queries.
    """
    def __init__(self, token_dim: int, num_modalities: int, num_tokens: int, dropout: float):
        super().__init__()
        max_sources = num_modalities - 1
        self.num_tokens  = num_tokens
        self.token_dim   = token_dim
        self.linear = nn.Sequential(
            nn.Linear(max_sources * num_tokens * token_dim, num_tokens * token_dim),
            nn.LayerNorm(num_tokens * token_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        target_index: int,
        modality_tokens: torch.Tensor,    # [B, M, N, D]
        aggregated_tokens: torch.Tensor,  # unused — kept for API compatibility
        available_mask: torch.Tensor,     # [B, M]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        b, m, n, d = modality_tokens.shape
        valid_projection = torch.zeros(b, device=modality_tokens.device, dtype=torch.bool)
        source_blocks = []
        for j in range(m):
            if j == target_index:
                continue
            avail_rows = available_mask[:, j].bool()
            tokens_j = modality_tokens.new_zeros(b, n, d)
            if avail_rows.any():
                valid_projection[avail_rows] = True
                tokens_j[avail_rows] = modality_tokens[avail_rows, j]
            source_blocks.append(tokens_j)
        flat = torch.cat(source_blocks, dim=1).flatten(start_dim=1)  # [B, (M-1)*N*D]
        projected = self.linear(flat).view(b, n, d)
        projected = torch.where(
            valid_projection[:, None, None], projected, torch.zeros_like(projected)
        )
        return projected, valid_projection


class Projector(nn.Module):
    """
    Cross-attention MMP-style projector for one target modality.

    Receives pre-computed aggregated tokens from ModalityAggregator and uses
    them to estimate missing modality tokens via inter-modality cross-attention:
      1) query target's aggregated tokens against each available source's agg tokens
      2) use the attended result to refine the source's fine-grained tokens
      3) concatenate refined source blocks and project to target token space
    """
    def __init__(
        self,
        token_dim: int,
        num_modalities: int,
        num_tokens: int,
        num_heads: int,
        dropout: float,
        mlp_hidden_dim: int,
    ):
        super().__init__()
        self.num_modalities = num_modalities
        self.num_tokens = num_tokens
        self.token_dim = token_dim

        self.missing_to_source_agg_attn = CrossAttentionBlock(token_dim, num_heads, dropout)
        self.refine_source_tokens_attn = CrossAttentionBlock(token_dim, num_heads, dropout)

        max_sources = num_modalities - 1
        self.project_mlp = nn.Sequential(
            nn.Linear(max_sources * num_tokens * token_dim, mlp_hidden_dim),
            nn.LayerNorm(mlp_hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden_dim, num_tokens * token_dim),
        )

    def forward(
        self,
        target_index: int,
        modality_tokens: torch.Tensor,    # [B, M, N, D]
        aggregated_tokens: torch.Tensor,  # [B, M, K, D]  pre-computed by ModalityAggregator
        available_mask: torch.Tensor,     # [B, M]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        b, m, n, d = modality_tokens.shape
        # For missing targets the aggregator keeps the learnable base queries,
        # which serve as the cross-modal query anchor
        target_agg = aggregated_tokens[:, target_index]  # [B, K, D]

        source_blocks = []
        valid_projection = torch.zeros(b, device=modality_tokens.device, dtype=torch.bool)

        for j in range(m):
            if j == target_index:
                continue

            avail_rows = available_mask[:, j].bool()
            refined_full = modality_tokens.new_zeros(b, n, d)

            if avail_rows.any():
                valid_projection[avail_rows] = True
                x_ij = self.missing_to_source_agg_attn(
                    query=target_agg[avail_rows],
                    key_value=aggregated_tokens[avail_rows, j],
                )
                refined = self.refine_source_tokens_attn(
                    query=modality_tokens[avail_rows, j],
                    key_value=x_ij,
                )
                refined_full[avail_rows] = refined.to(dtype=refined_full.dtype)

            source_blocks.append(refined_full)

        concat_sources = torch.cat(source_blocks, dim=1)  # [B, (M-1)*N, D]
        flat = concat_sources.flatten(start_dim=1)
        projected = self.project_mlp(flat).view(b, n, d)
        projected = torch.nan_to_num(projected)

        projected = torch.where(
            valid_projection[:, None, None],
            projected,
            torch.zeros_like(projected),
        )
        return projected, valid_projection


class MaskedFusionModule(nn.Module):
    def __init__(
        self,
        token_dim: int,
        num_modalities: int,
        num_tokens: int,
        num_heads: int,
        dropout: float,
        fusion_hidden_dim: int,
        use_modality_type_embeddings: bool = True,
    ):
        super().__init__()
        self.num_modalities = num_modalities
        self.num_tokens = num_tokens
        self.use_modality_type_embeddings = use_modality_type_embeddings

        self.cls_token = nn.Parameter(torch.randn(1, 1, token_dim) * 0.02)
        if use_modality_type_embeddings:
            self.modality_type_embeddings = nn.Parameter(
                torch.randn(num_modalities, 1, token_dim) * 0.02
            )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=token_dim,
            nhead=num_heads,
            dim_feedforward=token_dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=2)

        self.out = nn.Sequential(
            nn.Linear(token_dim, fusion_hidden_dim),
            nn.LayerNorm(fusion_hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        substituted_tokens: torch.Tensor,
        token_presence_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # substituted_tokens: [B, M, N, D]
        b, m, n, d = substituted_tokens.shape

        x = substituted_tokens
        if self.use_modality_type_embeddings:
            x = x + self.modality_type_embeddings.unsqueeze(0)

        x = x.view(b, m * n, d)

        cls = self.cls_token.expand(b, -1, -1)
        x = torch.cat([cls, x], dim=1)

        key_padding_mask = None
        if token_presence_mask is not None:
            # token_presence_mask: [B, M] -> expand to [B, M*N]
            expanded = token_presence_mask.unsqueeze(-1).expand(-1, -1, n).reshape(b, m * n)
            cls_mask = torch.ones(b, 1, device=expanded.device, dtype=expanded.dtype)
            expanded = torch.cat([cls_mask, expanded], dim=1)
            key_padding_mask = ~(expanded.bool())

        x = self.encoder(x, src_key_padding_mask=key_padding_mask)
        cls_out = x[:, 0]
        return self.out(cls_out)


class MultimodalClassifier(nn.Module):
    MODALITY_NAMES = ("genomics", "image", "clinical")

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.num_modalities = 3

        self.genomics_encoder = GenomicsEncoder(cfg.genomics_dim, cfg.encoder_hidden_dim, cfg.dropout)
        self.image_encoder = ImageEncoder(
            cfg.image_dim,
            cfg.encoder_hidden_dim,
            cfg.dropout,
            aggregation=cfg.image_aggregation,
        )
        clinical_hidden = cfg.clinical_encoder_hidden_dim or cfg.encoder_hidden_dim
        self.clinical_encoder = ClinicalEncoder(cfg.clinical_dim, clinical_hidden, cfg.dropout)

        self.genomics_proj = ProjectionHead(cfg.encoder_hidden_dim, cfg.projection_dim, cfg.dropout)
        self.image_proj = ProjectionHead(cfg.encoder_hidden_dim, cfg.projection_dim, cfg.dropout)
        self.clinical_proj = ProjectionHead(clinical_hidden, cfg.projection_dim, cfg.dropout)

        # Per-modality auxiliary classifier heads — give each encoder a direct
        # gradient path to the label so a strong modality (genomics) can't
        # starve a weaker one (image) of signal through the shared fusion loss.
        # Only used when cfg.aux_loss_weight > 0 (see MultimodalLoss).
        self.aux_classifiers = nn.ModuleDict({
            name: nn.Linear(cfg.projection_dim, cfg.num_classes)
            for name in self.MODALITY_NAMES
        })

        self.genomics_tokenizer = VectorToTokens(
            cfg.projection_dim, cfg.num_modality_tokens, cfg.projection_dim, cfg.dropout
        )
        self.clinical_tokenizer = VectorToTokens(
            cfg.projection_dim, cfg.num_modality_tokens, cfg.projection_dim, cfg.dropout
        )
        self.image_vector_tokenizer = VectorToTokens(
            cfg.projection_dim, cfg.num_modality_tokens, cfg.projection_dim, cfg.dropout
        )
        self.image_tile_tokenizer = TileToFixedTokens(
            input_dim=cfg.image_dim,
            token_dim=cfg.projection_dim,
            num_tokens=cfg.num_modality_tokens,
            num_heads=cfg.projection_num_heads,
            dropout=cfg.dropout,
            self_attn_layers=cfg.tile_self_attn_layers,
        )

        self.modality_aggregator = ModalityAggregator(
            token_dim=cfg.projection_dim,
            num_modalities=self.num_modalities,
            num_agg_tokens=cfg.num_agg_tokens,
            num_heads=cfg.projection_num_heads,
            dropout=cfg.dropout,
        )

        if cfg.projection_type == "cross_attention":
            self.mask_projectors = nn.ModuleList([
                Projector(
                    token_dim=cfg.projection_dim,
                    num_modalities=self.num_modalities,
                    num_tokens=cfg.num_modality_tokens,
                    num_heads=cfg.projection_num_heads,
                    dropout=cfg.dropout,
                    mlp_hidden_dim=cfg.token_mlp_hidden_dim,
                )
                for _ in range(self.num_modalities)
            ])
        elif cfg.projection_type == "linear":
            self.mask_projectors = nn.ModuleList([
                LinearProjector(
                    token_dim=cfg.projection_dim,
                    num_modalities=self.num_modalities,
                    num_tokens=cfg.num_modality_tokens,
                    dropout=cfg.dropout,
                )
                for _ in range(self.num_modalities)
            ])
        else:  # "none" — dropout only, no projection
            self.mask_projectors = None

        self.fusion = MaskedFusionModule(
            token_dim=cfg.projection_dim,
            num_modalities=self.num_modalities,
            num_tokens=cfg.num_modality_tokens,
            num_heads=cfg.fusion_num_heads,
            dropout=cfg.dropout,
            fusion_hidden_dim=cfg.fusion_hidden_dim,
            use_modality_type_embeddings=cfg.use_modality_type_embeddings,
        )

        self.classifier = nn.Sequential(
            nn.Linear(cfg.fusion_hidden_dim, cfg.fusion_hidden_dim // 2),
            nn.LayerNorm(cfg.fusion_hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.fusion_hidden_dim // 2, cfg.num_classes),
        )

        # Per-modality dropout probabilities, order = MODALITY_NAMES.
        # Not a learned parameter — persistent=False keeps it out of the
        # checkpoint state_dict (derived purely from cfg).
        dropout_probs = [
            cfg.genomics_dropout_prob if cfg.genomics_dropout_prob is not None else cfg.modality_dropout_prob,
            cfg.image_dropout_prob    if cfg.image_dropout_prob    is not None else cfg.modality_dropout_prob,
            cfg.clinical_dropout_prob if cfg.clinical_dropout_prob is not None else cfg.modality_dropout_prob,
        ]
        self.register_buffer(
            "modality_dropout_probs",
            torch.tensor(dropout_probs, dtype=torch.float32),
            persistent=False,
        )

    def _stochastic_modality_dropout(
        self,
        natural_mask: torch.Tensor,
        probs: torch.Tensor,
    ) -> torch.Tensor:
        if (not self.training) or bool(torch.all(probs <= 0.0)):
            return natural_mask.float()

        natural_mask = natural_mask.float()
        drop = torch.bernoulli(probs.unsqueeze(0).expand_as(natural_mask))
        effective_mask = natural_mask * (1.0 - drop)

        no_available = effective_mask.sum(dim=1) == 0
        if no_available.any():
            effective_mask[no_available] = natural_mask[no_available]
        return effective_mask

    def encode_to_tokens(
        self,
        genomics: torch.Tensor,
        image: torch.Tensor,
        clinical: torch.Tensor,
        effective_mask: torch.Tensor,
        image_tile_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # Zero-fill inputs for stochastically dropped modalities BEFORE encoding.
        # This forces encoders to see genuine zero inputs (simulating missing data)
        # rather than encoding real features that are later ignored at fusion.
        g_mask = effective_mask[:, 0].unsqueeze(-1)          # [B, 1]
        c_mask = effective_mask[:, 2].unsqueeze(-1)          # [B, 1]
        i_mask = effective_mask[:, 1]                        # [B]

        genomics_in = genomics * g_mask
        clinical_in = clinical * c_mask

        if image.dim() == 3:
            # [B, N, D] — zero entire tile sequence if modality is dropped
            image_in = image * i_mask.unsqueeze(-1).unsqueeze(-1)
        else:
            image_in = image * i_mask.unsqueeze(-1)

        g_vec = self.genomics_proj(self.genomics_encoder(genomics_in))
        c_vec = self.clinical_proj(self.clinical_encoder(clinical_in))

        if image_in.dim() == 3:
            i_vec = self.image_proj(self.image_encoder(image_in, image_tile_mask))
            i_tokens = self.image_tile_tokenizer(image_in, image_tile_mask)
        else:
            i_vec = self.image_proj(self.image_encoder(image_in, None))
            i_tokens = self.image_vector_tokenizer(i_vec)

        g_tokens = self.genomics_tokenizer(g_vec)
        c_tokens = self.clinical_tokenizer(c_vec)

        modality_tokens = torch.stack([g_tokens, i_tokens, c_tokens], dim=1)  # [B, M, N, D]
        modality_vecs   = torch.stack([g_vec, i_vec, c_vec], dim=1)          # [B, M, projection_dim]
        return modality_tokens, modality_vecs

    def build_substituted_tokens(
        self,
        actual_tokens: torch.Tensor,
        effective_mask: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        b, m, n, d = actual_tokens.shape

        aggregated_tokens = self.modality_aggregator(actual_tokens, effective_mask)  # [B, M, K, D]

        if self.cfg.projection_type == "none":
            # Dropout only: missing modalities stay as zeros (already zeroed in encode_to_tokens)
            projected_missing_tokens = torch.zeros_like(actual_tokens)
            projection_valid_masks   = torch.zeros(b, m, device=actual_tokens.device)
        else:
            projected_missing_tokens = []
            projection_valid_masks   = []
            for target_idx in range(m):
                pred_tokens, valid_projection = self.mask_projectors[target_idx](
                    target_index=target_idx,
                    modality_tokens=actual_tokens,
                    aggregated_tokens=aggregated_tokens,
                    available_mask=effective_mask,
                )
                projected_missing_tokens.append(pred_tokens)
                projection_valid_masks.append(valid_projection)
            projected_missing_tokens = torch.stack(projected_missing_tokens, dim=1)
            projection_valid_masks   = torch.stack(projection_valid_masks, dim=1).float()

        eff = effective_mask[:, :, None, None]
        substituted = eff * actual_tokens + (1.0 - eff) * projected_missing_tokens

        return {
            "actual_tokens":             actual_tokens,
            "projected_missing_tokens":  projected_missing_tokens,
            "projection_valid_masks":    projection_valid_masks,
            "substituted_tokens":        substituted,
            "aggregated_tokens":         aggregated_tokens,
        }

    def compute_modality_similarity(
        self,
        aggregated_tokens: torch.Tensor,  # [B, M, K, D]
    ) -> torch.Tensor:                    # [B, M, M]
        """
        Pairwise cosine similarity between per-modality aggregated token means.
        Row/column order matches MODALITY_NAMES: (genomics, image, clinical).
        Use this at inference time for inter-modality alignment visualisation.
        """
        mean_repr = aggregated_tokens.mean(dim=2)           # [B, M, D]
        mean_repr = F.normalize(mean_repr, dim=-1)          # unit vectors
        return torch.bmm(mean_repr, mean_repr.transpose(1, 2))  # [B, M, M]

    def forward(
        self,
        genomics: torch.Tensor,
        image: torch.Tensor,
        clinical: torch.Tensor,
        modality_mask: torch.Tensor,
        image_tile_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        natural_mask = modality_mask.float()
        effective_mask = self._stochastic_modality_dropout(
            natural_mask,
            self.modality_dropout_probs.to(natural_mask.device),
        )

        actual_tokens, modality_vecs = self.encode_to_tokens(
            genomics=genomics,
            image=image,
            clinical=clinical,
            effective_mask=effective_mask,
            image_tile_mask=image_tile_mask,
        )

        # Auxiliary per-modality logits — computed from each encoder's own
        # projected vector, independent of fusion. See MultimodalLoss.
        aux_logits = torch.stack(
            [
                self.aux_classifiers[name](modality_vecs[:, i])
                for i, name in enumerate(self.MODALITY_NAMES)
            ],
            dim=1,
        )  # [B, M, num_classes]

        token_dict = self.build_substituted_tokens(actual_tokens, effective_mask)
        fused = self.fusion(
            substituted_tokens=token_dict["substituted_tokens"],
            token_presence_mask=torch.where(
                (effective_mask + token_dict["projection_valid_masks"]) > 0,
                torch.ones_like(effective_mask),
                torch.zeros_like(effective_mask),
            ),
        )
        logits = self.classifier(fused)

        artificially_masked = ((natural_mask == 1.0) & (effective_mask == 0.0)).float()

        # Alignment targets: tokens of the REAL input (natural mask), not of the
        # zero-filled input seen by the encoder after stochastic dropout.
        # Only needed when some modality was artificially dropped.
        align_target_tokens = actual_tokens
        if (self.training and self.cfg.use_align_loss and self.cfg.align_to_natural
                and bool(artificially_masked.any())):
            with torch.no_grad():
                align_target_tokens, _ = self.encode_to_tokens(
                    genomics=genomics,
                    image=image,
                    clinical=clinical,
                    effective_mask=natural_mask,
                    image_tile_mask=image_tile_mask,
                )

        return {
            "logits": logits,
            "aux_logits": aux_logits,
            "fused": fused,
            "natural_mask": natural_mask,
            "effective_mask": effective_mask,
            "artificially_masked": artificially_masked,
            "actual_tokens": token_dict["actual_tokens"],
            "align_target_tokens": align_target_tokens,
            "projected_missing_tokens": token_dict["projected_missing_tokens"],
            "projection_valid_masks": token_dict["projection_valid_masks"],
            "substituted_tokens": token_dict["substituted_tokens"],
            "aggregated_tokens": token_dict["aggregated_tokens"],
        }


class FocalLoss(nn.Module):
    """Focal loss with optional class weighting and label smoothing.
    """
    def __init__(
        self,
        gamma:           float = 2.0,
        weight:          Optional[torch.Tensor] = None,
        label_smoothing: float = 0.0,
    ) -> None:
        super().__init__()
        self.gamma           = gamma
        self.register_buffer("weight", weight)
        self.label_smoothing = label_smoothing

    def forward(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        C    = logits.size(1)
        log_p = F.log_softmax(logits, dim=1)   # [B, C]
        p     = log_p.exp()                     # [B, C]

        # Focal modulation weight per sample
        p_t     = p.gather(1, labels.unsqueeze(1)).squeeze(1)   # [B]
        focal_w = (1.0 - p_t) ** self.gamma                     # [B]

        # Per-sample CE (with optional label smoothing on the target)
        if self.label_smoothing > 0.0:
            smooth      = self.label_smoothing / C
            one_hot     = torch.zeros_like(p).scatter_(1, labels.unsqueeze(1), 1.0)
            soft_target = one_hot * (1.0 - self.label_smoothing) + smooth
            ce          = -(soft_target * log_p).sum(dim=1)      # [B]
        else:
            ce = -log_p.gather(1, labels.unsqueeze(1)).squeeze(1)  # [B]

        # Apply class weights (α_t)
        if self.weight is not None:
            alpha_t = self.weight.to(logits.device)[labels]
            loss = (alpha_t * focal_w * ce).mean()
        else:
            loss = (focal_w * ce).mean()

        return loss


class MultimodalLoss(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cls_w        = cfg.cls_loss_weight
        self.align_w      = cfg.align_loss_weight
        self.aux_w        = cfg.aux_loss_weight
        self.use_align    = cfg.use_align_loss

        class_weights = None
        if cfg.class_weights is not None:
            class_weights = torch.tensor(cfg.class_weights, dtype=torch.float32)

        if cfg.focal_gamma > 0.0:
            self.cls_loss = FocalLoss(
                gamma           = cfg.focal_gamma,
                weight          = class_weights,
                label_smoothing = cfg.label_smoothing,
            )
        else:
            self.cls_loss = nn.CrossEntropyLoss(
                weight          = class_weights,
                label_smoothing = cfg.label_smoothing,
            )
        self.align_loss_fn = nn.SmoothL1Loss(reduction="none")
        # Per-sample, per-modality CE for the auxiliary loss — 'none' reduction
        # so each modality can be averaged only over samples where it was
        # actually present (see aux_loss below).
        self.aux_loss_fn = nn.CrossEntropyLoss(
            weight          = class_weights,
            label_smoothing = cfg.label_smoothing,
            reduction       = "none",
        )

    def alignment_loss(
        self,
        actual_tokens: torch.Tensor,
        projected_missing_tokens: torch.Tensor,
        artificially_masked: torch.Tensor,
        projection_valid_masks: torch.Tensor,
    ) -> torch.Tensor:
        # actual/projected: [B,M,N,D], masks: [B,M]
        mask = artificially_masked * projection_valid_masks
        if mask.sum() == 0:
            return actual_tokens.new_zeros(())

        # Stop-gradient on the target (actual tokens) — prevents representation
        # collapse where the encoder trivially minimises alignment loss by
        # making all projections converge to the same point.
        target = actual_tokens.detach()

        token_loss = self.align_loss_fn(projected_missing_tokens, target).mean(dim=(-1, -2))  # [B,M]
        token_loss = token_loss * mask
        return token_loss.sum() / mask.sum().clamp_min(1.0)

    def aux_loss(
        self,
        aux_logits: torch.Tensor,      # [B, M, C]
        labels: torch.Tensor,          # [B]
        effective_mask: torch.Tensor,  # [B, M] — which modality actually fed the encoder
    ) -> torch.Tensor:
        """
        Per-modality classification loss, averaged only over samples where that
        modality was actually present (natural + not stochastically dropped),
        then averaged across modalities with equal weight — so a modality
        present in every sample (e.g. genomics) can't drown out one present
        in only a subset (e.g. image) the way the shared fusion loss does.
        """
        per_modality = []
        for m in range(aux_logits.shape[1]):
            ce = self.aux_loss_fn(aux_logits[:, m], labels)     # [B]
            w  = effective_mask[:, m]
            denom = w.sum().clamp_min(1.0)
            per_modality.append((ce * w).sum() / denom)
        return torch.stack(per_modality).mean()

    def forward(self, outputs: Dict[str, torch.Tensor], labels: torch.Tensor) -> Dict[str, torch.Tensor]:
        cls = self.cls_loss(outputs["logits"], labels)
        if self.use_align:
            align = self.alignment_loss(
                actual_tokens=outputs.get("align_target_tokens", outputs["actual_tokens"]),
                projected_missing_tokens=outputs["projected_missing_tokens"],
                artificially_masked=outputs["artificially_masked"],
                projection_valid_masks=outputs["projection_valid_masks"],
            )
        else:
            align = cls.new_zeros(())
        if self.aux_w > 0.0:
            aux = self.aux_loss(outputs["aux_logits"], labels, outputs["effective_mask"])
        else:
            aux = cls.new_zeros(())
        total = self.cls_w * cls + self.align_w * align + self.aux_w * aux
        return {"total": total, "cls": cls, "align": align, "aux": aux}