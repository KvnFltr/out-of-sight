"""End-to-end smoke test on the ``tiny`` preset: data -> tokenizer -> suite -> cost -> figures."""

import json

from outofsight.cli.main import main


def test_end_to_end_tiny(tmp_path):
    work, res = tmp_path / "work", tmp_path / "results"
    main(["--config", "tiny", "--workdir", str(work), "--results", str(res), "all"])
    runs = sorted(p.name for p in (res / "runs").iterdir() if (p / "done.json").exists())
    assert "world-ssm-main-s0" in runs and "policy-attn8-main-s0" in runs
    perm = json.loads((res / "permanence" / "world-memtok-main-s0.json").read_text())
    assert len(perm["gaps"]["correct"]) == 12 and set(perm["gaps"]["gap"]) == {4, 8, 40}
    ic = json.loads((res / "incontext" / "policy-ssm-main-s0.json").read_text())
    assert len(ic["returns"]) == 4 and len(ic["returns"][0]) == 3
    assert (res / "cost" / "cpu.json").exists()
    assert (res / "macros.tex").exists() and (res / "figures" / "permanence_vs_gap.png").exists()
    # a second run is fully cached
    main(["--config", "tiny", "--workdir", str(work), "--results", str(res), "suite"])
