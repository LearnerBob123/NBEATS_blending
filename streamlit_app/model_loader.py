"""Model registry access and checkpoint loading."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import torch
from darts.models import NBEATSModel

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
REGISTRY_FILE = MODELS_DIR / "model_registry.json"


def load_registry(registry_path: Optional[Path] = None) -> Dict[str, Any]:
    """Load the full model registry dict."""
    registry_path = registry_path or REGISTRY_FILE
    with registry_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def list_models(registry: Dict[str, Any]) -> List[str]:
    """Return sorted model names."""
    return sorted(registry.keys())


def model_display_label(name: str, entry: Dict[str, Any]) -> str:
    """Readable one-liner for dropdown display."""
    cfg = entry.get("config", {})
    zone = entry.get("zone", "?")
    layers = cfg.get("num_layers", "?")
    width = cfg.get("layer_widths", "?")
    icl = cfg.get("input_chunk_length", "?")
    months_label = entry.get("requested_months_label") or cfg.get("requested_months_label", "")
    mape = entry.get("metrics", {}).get("test_MAPE")
    mape_str = f" | MAPE={mape:.2f}%" if mape is not None else ""
    return f"{name}  [{zone} | {layers}L {width}W icl={icl} {months_label}{mape_str}]"


def load_model(model_name: str, entry: Dict[str, Any]) -> NBEATSModel:
    """Load best checkpoint for a model."""
    torch.serialization.add_safe_globals([torch.optim.Adam])
    model = NBEATSModel.load_from_checkpoint(
        model_name=model_name,
        best=True,
    )
    return model


def load_scaler(entry: Dict[str, Any]):
    """Load the persisted Darts Scaler for a model."""
    scaler_path = entry.get("scaler_path", "")
    # Registry stores relative paths from project root
    abs_path = Path(__file__).resolve().parent.parent / scaler_path
    return joblib.load(abs_path)


# ---------------------------------------------------------------------------
# Directory-based model discovery
# ---------------------------------------------------------------------------

def discover_models_in_directory(directory: Path) -> Dict[str, Any]:
    """Scan *directory* for valid N-BEATS model artifacts and return a
    registry-compatible dict ``{model_name: entry}``.

    A subfolder is considered a valid model when:
    - it contains a ``scaler.joblib`` file, AND
    - a matching checkpoint directory exists under ``darts_logs/``.
    """
    project_root = Path(__file__).resolve().parent.parent
    darts_logs = project_root / "darts_logs"
    discovered: Dict[str, Any] = {}

    if not directory.is_dir():
        return discovered

    for child in sorted(directory.iterdir()):
        if not child.is_dir():
            continue
        model_name = child.name
        scaler_file = child / "scaler.joblib"
        if not scaler_file.exists():
            continue
        # Ensure a checkpoint dir exists in darts_logs (Darts loads from there)
        ckpt_dir = darts_logs / model_name
        if not ckpt_dir.is_dir():
            continue
        # Build a minimal registry-style entry
        discovered[model_name] = {
            "zone": _infer_zone(model_name),
            "config": _parse_config_from_name(model_name),
            "metrics": {},
            "checkpoint_dir": str(child.relative_to(project_root)),
            "scaler_path": str(scaler_file.relative_to(project_root)),
        }
    return discovered


def _infer_zone(model_name: str) -> str:
    """Best-effort zone inference from folder name."""
    low = model_name.lower()
    for zone_tag, zone_label in [
        ("tpcodl", "TPCODL Demand"),
        ("tpwodl", "TPWODL Demand"),
        ("tpnodl", "TPNODL Demand"),
        ("tpsosdl", "TPSOSDL Demand"),
        ("total", "Total Demand"),
    ]:
        if zone_tag in low:
            return zone_label
    return "Unknown"


def _parse_config_from_name(model_name: str) -> Dict[str, Any]:
    """Extract layer / width / context info embedded in the folder name."""
    import re
    cfg: Dict[str, Any] = {}
    m = re.search(r"(\d+)l", model_name)
    if m:
        cfg["num_layers"] = int(m.group(1))
    m = re.search(r"(\d+)w", model_name)
    if m:
        cfg["layer_widths"] = int(m.group(1))
    m = re.search(r"ctx(\d+)d", model_name)
    if m:
        days = int(m.group(1))
        cfg["input_chunk_length"] = days * 96  # 96 steps/day @ 15-min
    return cfg
