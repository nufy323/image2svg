"""交点 U-Net 的全部可调常数。验证集冻结前不得按测试集回写。"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field


TYPE_CLASS_NAMES: tuple[str, ...] = ("X", "T", "L", "tangent")
TYPE_CLASS_TO_INDEX: dict[str, int] = {
    name: index for index, name in enumerate(TYPE_CLASS_NAMES)
}
TYPE_IGNORE_INDEX = 255
N_TYPE_CLASSES = len(TYPE_CLASS_NAMES)

DEFAULT_PATCH_SIZE = 256
ABLATION_PATCH_SIZE = 384
DEFAULT_CANVAS_SIZE = 256
SYSTEM_CANVAS_SIZE = 1024

HEATMAP_SIGMA_PX = 2.0
TYPE_LABEL_RADIUS_PX = 3.0
OVERLAP_INK_THRESHOLD = 128

TRAIN_BASE_SCENE_COUNT = 30_000
SMOKE_BASE_SCENE_COUNT = 512
PILOT_MID_SCENE_COUNT = 1_000
PILOT_BASE_SCENE_COUNT = 5_000
POSITIVE_FRACTION = 0.50
NEAR_MISS_FRACTION = 0.25
BACKGROUND_FRACTION = 0.25
TRAIN_SPLIT_FRACTION = 0.70
VAL_SPLIT_FRACTION = 0.15
TEST_SPLIT_FRACTION = 0.15

ANGLE_BUCKETS: tuple[tuple[str, float, float], ...] = (
    ("5to15", 5.0, 15.0),
    ("15to30", 15.0, 30.0),
    ("30to60", 30.0, 60.0),
    ("60to90", 60.0, 90.0),
)
SWEEP_DEGREES_CHOICES: tuple[float, ...] = (30.0, 60.0, 90.0, 140.0, 360.0)
GAP_BUCKETS: tuple[tuple[str, float, float], ...] = (
    ("0p5to2", 0.5, 2.0),
    ("2to4", 2.0, 4.0),
    ("4to8", 4.0, 8.0),
)
STROKE_WIDTH_CHOICES: tuple[float, ...] = (1.0, 2.0, 3.0, 4.0, 5.0, 6.0)

TANGENT_GAP_TOLERANCE_PX = 0.5
NEAR_MISS_GAP_MAX_PX = 8.0
FULL_CIRCLE_SWEEP_TOLERANCE_DEGREES = 0.5
ARC_ANGLE_TOLERANCE_DEGREES = 1.0

UNET_BASE_CHANNELS = 32
UNET_DEPTH = 4
UNET_GROUP_NORM_GROUPS = 8

LOSS_HEATMAP_WEIGHT = 1.0
LOSS_TYPE_WEIGHT = 0.5
LOSS_OVERLAP_WEIGHT = 0.5
FOCAL_ALPHA = 0.25
FOCAL_GAMMA = 2.0
HEATMAP_POS_THRESHOLD = 0.1
HEATMAP_PEAK_THRESHOLD = 0.9
HEATMAP_NEG_BETA = 4.0
HEATMAP_NEG_HARD_K = 128
HEATMAP_PRIOR_BIAS = -2.19
HEATMAP_ONLY = True

DEFAULT_DEVICE = "mps"
TRAIN_BATCH_SIZE = 4
GRADIENT_ACCUMULATION_STEPS = 4
DATALOADER_NUM_WORKERS = 0
ADAMW_LR = 3e-4
ADAMW_WEIGHT_DECAY = 1e-4
MAX_EPOCHS = 80
EARLY_STOP_PATIENCE = 10
GRADIENT_CLIP_NORM = 1.0
USE_MPS_AMP = False
DEFAULT_SEED = 0

SLIDING_WINDOW_STRIDE = 192
PEAK_THRESHOLD = 0.9
PEAK_ABS_MIN = 0.20
PEAK_SCORE_FRACTION = 0.50
NMS_RADIUS_PX = 4.0
ASSOCIATE_LINE_DISTANCE_PX = 4.0
ASSOCIATE_CIRCLE_DISTANCE_PX = 4.0
OVERLAP_MASK_RADIUS_MULTIPLE = 4.0
ARM_SAMPLE_OUTER_MULTIPLE = 12.0
MIN_ARM_INK_PIXELS = 12
DIRECTION_HIST_BINS = 36
MIN_DIRECTION_SEPARATION_DEGREES = 8.0
STRIP_HALF_WIDTH_MULTIPLE = 1.5
FIT_RESIDUAL_MAX_PX = 2.0
HINT_CONFIDENCE_MIN = 0.25
MATCH_RADII_VIEWBOX_UNITS: tuple[float, ...] = (4.0, 8.0, 16.0)
JUNCTION_F1_RADIUS_PX = 2.0

GATE_A_TOPOLOGY_GAIN_PP = 10.0
GATE_A_L0_RECALL_DROP_MAX_PP = 1.0
GATE_B_JUNCTION_F1 = 0.95
GATE_B_TYPE_MACRO_F1 = 0.90
GATE_B_NEAR_MISS_FP_MAX = 0.02
GATE_B_L3_F1_DROP_MAX_PP = 5.0
GATE_C_TOPOLOGY_GAIN_PP = 10.0
GATE_C_L0_RECALL_DROP_MAX_PP = 1.0
GATE_C_NORMAL_MEAN_MAX_PX = 0.5

QUALITATIVE_GOLD_NAMES: tuple[str, ...] = (
    "qual_x_90",
    "qual_x_60",
    "qual_x_30",
    "qual_x_15",
    "qual_t",
    "qual_l",
    "qual_tangent",
)


@dataclass(frozen=True)
class JunctionTrainConfig:
    """一次训练运行的快照。写入 checkpoint，保证续训与报告可复现。"""

    seed: int = DEFAULT_SEED
    device: str = DEFAULT_DEVICE
    patch_size: int = DEFAULT_PATCH_SIZE
    canvas_size: int = DEFAULT_CANVAS_SIZE
    base_scene_count: int = TRAIN_BASE_SCENE_COUNT
    include_l3: bool = True
    include_overlap_head: bool = True
    heatmap_only: bool = HEATMAP_ONLY
    use_amp: bool = USE_MPS_AMP
    batch_size: int = TRAIN_BATCH_SIZE
    gradient_accumulation_steps: int = GRADIENT_ACCUMULATION_STEPS
    num_workers: int = DATALOADER_NUM_WORKERS
    learning_rate: float = ADAMW_LR
    weight_decay: float = ADAMW_WEIGHT_DECAY
    max_epochs: int = MAX_EPOCHS
    patience: int = EARLY_STOP_PATIENCE
    gradient_clip_norm: float = GRADIENT_CLIP_NORM
    heatmap_sigma_px: float = HEATMAP_SIGMA_PX
    peak_threshold: float = PEAK_THRESHOLD
    heatmap_loss_weight: float = LOSS_HEATMAP_WEIGHT
    type_loss_weight: float = LOSS_TYPE_WEIGHT
    overlap_loss_weight: float = LOSS_OVERLAP_WEIGHT
    base_channels: int = UNET_BASE_CHANNELS
    depth: int = UNET_DEPTH
    extra: dict[str, object] = field(default_factory=dict)

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def angle_bucket_name(angle_degrees: float) -> str:
    clamped = max(0.0, min(90.0, float(angle_degrees)))
    for name, low, high in ANGLE_BUCKETS:
        if low <= clamped < high or (name == ANGLE_BUCKETS[-1][0] and clamped == high):
            return name
    return "other"


def gap_bucket_name(gap_px: float) -> str:
    for name, low, high in GAP_BUCKETS:
        if low <= gap_px < high or (name == GAP_BUCKETS[-1][0] and abs(gap_px - high) < 1e-9):
            return name
    return "other"
