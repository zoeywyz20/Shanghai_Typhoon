from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT.parent / "dynamic_heva"
RELEASE = SOURCE / "outputs/five_case_equal_weight"
CASES = ("case12", "case14", "case15", "case19", "case20")
GROUPS = {
    "H": ("WMAX", "WDUR", "R1H", "R3H", "RTOT", "RDUR", "DC", "FVC", "SL", "RDLS"),
    "E": ("PD", "ASSET"),
    "V": ("AGE65", "AGE014", "GDP"),
    "A": ("SHELTER", "DFS", "DH"),
}
INDICATORS = tuple(name for group in GROUPS.values() for name in group)
DYNAMIC_INDICATORS = GROUPS["H"][:6]
STATIC_INDICATORS = tuple(name for name in INDICATORS if name not in DYNAMIC_INDICATORS)
assert len(DYNAMIC_INDICATORS) == 6 and len(STATIC_INDICATORS) == 12 and len(INDICATORS) == 18
DIMENSIONS = ("F_H", "F_E", "F_V", "F_A")
FEATURE_SETS = {"dimension": DIMENSIONS, "indicator": INDICATORS}
OUTPUTS = {"RF": ROOT / "RandomForest", "XGB": ROOT / "XGBoost", "SHAP": ROOT / "SHAP", "analyze": ROOT / "analyze", "supplement": ROOT / "outputs/ml_shap"}
N_GRID = 6872
TOP_N = 688
RANDOM_STATE = 42
