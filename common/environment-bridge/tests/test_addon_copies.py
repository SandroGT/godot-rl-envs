from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
ORIGINAL = ROOT / "common/simulation-bridge/addons/rl_bridge/rl_bridge.gd"


def test_every_simulation_carries_the_shared_addon_unchanged():
    copies = sorted(ROOT.glob("environments/*/simulation/addons/rl_bridge/rl_bridge.gd"))
    assert copies, "No simulation carries the bridge addon."
    for copy in copies:
        assert copy.read_bytes() == ORIGINAL.read_bytes(), f"{copy} differs from {ORIGINAL}"
