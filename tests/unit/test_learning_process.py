import pytest

from sn1per.config import load_config
from sn1per.experience import ExperienceStore
from sn1per.learning import start_learning_process


@pytest.mark.parametrize("with_store", [False, True])
def test_failed_learning_process_reports_failure_without_live_state(tmp_path, with_store) -> None:
    stores = (
        (ExperienceStore(tmp_path / "data", session_id="spawn-test", origin="SYNTHETIC"),)
        if with_store else ()
    )
    worker = start_learning_process(
        (),
        baseline_model=tmp_path / "missing-active",
        model_root=tmp_path / "models",
        report_root=tmp_path / "runs",
        candidate_id="candidate-failed",
        config=load_config("sn1per.yaml"),
        experience_stores=stores,
    )
    worker.join(timeout=30)
    assert not worker.is_alive()
    with pytest.raises(RuntimeError, match="candidate learning failed"):
        worker.result(timeout=1)
    assert not (tmp_path / "models" / "ACTIVE").exists()
