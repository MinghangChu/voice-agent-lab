"""把参数量、量化变体和官方显存要求换算成本地可部署分档。

权重显存下限只含权重（params × bits / 8），不含 KV cache、激活和运行时开销，
所以是下限而非可运行保证；官方给出的量化显存要求可以进一步提高分档。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

BITS_PER_PARAM = {"bf16": 16, "int8": 8, "int4": 4}
TIER_ORDER = {"A": 0, "B": 1, "C": 2}


@dataclass(frozen=True)
class LocalConstraints:
    vram_gb: float = 11.0
    disk_free_gb: float = 29.0
    tier_a_gb: float = 8.0
    tier_b_gb: float = 11.0

    def to_dict(self) -> dict:
        return asdict(self)


def weight_floors_gib(params: int) -> dict[str, float]:
    if params is None or params <= 0:
        raise ValueError(f"参数量必须为正数，收到 {params}")
    return {
        precision: params * bits / 8 / 1024**3
        for precision, bits in BITS_PER_PARAM.items()
    }


def tier_for(gb: float, constraints: LocalConstraints = LocalConstraints()) -> str:
    if gb <= constraints.tier_a_gb:
        return "A"
    if gb <= constraints.tier_b_gb:
        return "B"
    return "C"


def _worse(left: str, right: str) -> str:
    return left if TIER_ORDER[left] >= TIER_ORDER[right] else right


def assess_resources(record: dict, constraints: LocalConstraints = LocalConstraints()) -> dict:
    primary = record["snapshot"]["primary"]
    floors = weight_floors_gib(primary.get("params"))

    usable_variants = [variant for variant in record.get("variants", []) if variant.get("usable_for_s2s")]
    usable_precisions = sorted({"bf16", *(
        precision for variant in usable_variants for precision in variant.get("precisions", [])
    )})
    effective_floor = min(floors[precision] for precision in usable_precisions)
    derived_tier = tier_for(effective_floor, constraints)

    runtime_vram = record.get("runtime", {}).get("official_vram_gb")
    runtime_tier = tier_for(runtime_vram, constraints) if runtime_vram is not None else None
    local_tier = derived_tier if runtime_tier is None else _worse(derived_tier, runtime_tier)

    storage_gb = primary.get("storage_gb")
    disk_fits = storage_gb is not None and storage_gb <= constraints.disk_free_gb
    if not disk_fits:
        local_tier = "C"

    return {
        "floors_gib": floors,
        "usable_precisions": usable_precisions,
        "usable_variants": sorted(variant["label"] for variant in usable_variants),
        "effective_floor_gib": effective_floor,
        "derived_tier": derived_tier,
        "runtime_vram_gb": runtime_vram,
        "primary_storage_gb": storage_gb,
        "disk_fits": disk_fits,
        "local_tier": local_tier,
    }
