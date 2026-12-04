"""Capture a committed savepoint for resume tests without production history."""
from pathlib import Path
import subprocess
import sys
import textwrap

import torch


_ROOT = Path(__file__).resolve().parents[1]


def run_with_checkpoint_snapshot(config, out, method, target, snapshot, *extra, step):
    """Copy the latest checkpoint once at the requested learner savepoint.

    The wrapper runs only in this test subprocess. Copying the already committed
    bytes preserves the saved RNG/optimizer state without another serialization
    or a production checkpoint-retention setting.
    """
    snapshot = Path(snapshot)
    assert not snapshot.exists(), "A stale snapshot must not satisfy this test"
    counter = "training_episodes_completed" if method == "dqn" else "iteration"
    wrapper = textwrap.dedent("""
        from pathlib import Path
        import shutil
        import sys
        sys.path.insert(0, sys.argv.pop(1))
        snapshot = Path(sys.argv.pop(1))
        counter = sys.argv.pop(1)
        step = int(sys.argv.pop(1))
        from rl_matdesign import experiment, training
        save = training._save_checkpoint
        def capture_save(path, data, numbered_path=None):
            measurements = save(path, data, numbered_path=numbered_path)
            if data.get(counter) == step and not snapshot.exists():
                snapshot.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, snapshot)
            return measurements
        training._save_checkpoint = capture_save
        experiment.main()
        assert snapshot.is_file(), f"Requested savepoint {counter}={step} was never committed"
    """)
    command = [sys.executable, "-c", wrapper, str(_ROOT / "src"), str(snapshot),
               counter, str(step), "--config", str(config), "--out", str(out),
               "--device", "cpu", "--method", method, "--dqn-target-mode", target, *extra]
    result = subprocess.run(command, cwd=_ROOT, capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stdout[-3000:] + result.stderr[-5000:]
    assert snapshot.is_file() and snapshot.stat().st_size > 0
    saved = torch.load(snapshot, map_location="cpu", weights_only=False)
    final = torch.load(Path(out) / "checkpoint.pt", map_location="cpu", weights_only=False)
    assert saved[counter] == step < final[counter]
    assert 0 < saved["training_budget_state"]["counted"] < final["training_budget_state"]["counted"]
