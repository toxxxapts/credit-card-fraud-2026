from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


COMPETITION = "playground-series-s6e11"
TARGET = "is_fraud"
ID_COLUMN = "id"
RANDOM_STATE = 42

KNOWN_CATEGORICAL_COLUMNS = [
    "merchant_category",
    "card_type",
    "auth_method",
    "channel",
    "device_type",
]

KNOWN_BOOLEAN_COLUMNS = [
    "is_foreign_transaction",
    "is_new_merchant",
    "used_vpn",
    "ip_country_mismatch",
    "billing_shipping_mismatch",
    "is_ai_generated_scam_attempt",
]


@dataclass(frozen=True)
class ProjectPaths:
    root: Path
    data_dir: Path
    models_dir: Path
    outputs_dir: Path
    submissions_dir: Path

    @classmethod
    def from_root(cls, root: str | Path = ".", data_dir: str | Path | None = None) -> "ProjectPaths":
        root_path = Path(root).resolve()
        chosen_data_dir = Path(data_dir).resolve() if data_dir else root_path / "data" / "raw"
        return cls(
            root=root_path,
            data_dir=chosen_data_dir,
            models_dir=root_path / "models",
            outputs_dir=root_path / "outputs",
            submissions_dir=root_path / "submissions",
        )

    def ensure_output_dirs(self) -> None:
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.outputs_dir.mkdir(parents=True, exist_ok=True)
        self.submissions_dir.mkdir(parents=True, exist_ok=True)
