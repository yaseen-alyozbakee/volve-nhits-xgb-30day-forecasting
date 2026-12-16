"""CPU-only checks of prior architecture parity and input time causality.

The optional --original argument compares only AST-extracted class definitions;
it never executes the recovered script's data loading or training statements.
"""
import argparse
import ast
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from previous_hybrid import PreviousTCNGRU, FEATURES, RAW_INPUTS, engineer_features


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--original")
    args = parser.parse_args()
    torch.set_num_threads(2)
    dates = pd.date_range("2010-01-01", periods=240)
    rng = np.random.default_rng(2026)
    raw = pd.DataFrame(rng.uniform(1, 50, size=(240, len(RAW_INPUTS))), index=dates, columns=RAW_INPUTS)
    raw.iloc[4:8, 0] = np.nan
    raw.iloc[90:100, 3] = np.nan
    original = engineer_features(raw)
    mutated = raw.copy()
    mutated.iloc[180:] = 9e6
    altered = engineer_features(mutated)
    assert np.allclose(original.iloc[:180], altered.iloc[:180], equal_nan=True)
    assert original.shape == (240, 32)
    assert original.columns.tolist() == FEATURES
    report = dict(future_mutation_invariance="PASS", features=32, architecture_output_shape="PASS")
    torch.manual_seed(11)
    model = PreviousTCNGRU().eval()
    inp = torch.randn(3, 45, 32)
    with torch.no_grad():
        pred, alpha = model(inp)
    assert pred.shape == (3, 30) and alpha.shape == (30,)
    assert torch.allclose(alpha, torch.full((30,), .1))
    if args.original:
        path = Path(args.original)
        text = path.read_text(encoding="utf-8-sig")
        tree = ast.parse(text)
        classes = [n for n in tree.body if isinstance(n, ast.ClassDef)
                   and n.name in ["Chomp1d", "TemporalBlock", "FinalResidualSkipTCNGRU"]]
        assert len(classes) == 3
        namespace = dict(nn=nn, np=np, torch=torch, FEATURES=FEATURES, TCN_CHANNELS=32,
                         GRU_HIDDEN=48, DROPOUT=.15, HORIZON=30, ALPHA_INIT=.1, ALPHA_CAP=.35)
        exec(compile(ast.Module(body=classes, type_ignores=[]), "audited_original_classes", "exec"), namespace)
        original_model = namespace["FinalResidualSkipTCNGRU"]().eval()
        original_model.load_state_dict(model.state_dict(), strict=True)
        with torch.no_grad():
            expected, expected_alpha = original_model(inp)
        assert torch.equal(pred, expected) and torch.equal(alpha, expected_alpha)
        report.update(original_architecture_same_weights_identical_cpu_outputs="PASS",
                      original_class_source=str(path), original_source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                      maximum_prediction_difference=float((pred-expected).abs().max()))
    root = Path(__file__).resolve().parents[1]
    (root/"logs/previous_port_verification.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
