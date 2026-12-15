import sys
import warnings
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
warnings.filterwarnings("ignore")

from src.common import LOG_PATH, load_config, load_log, load_truth, split_by_time  # noqa: E402
from src.forecast import DemandModel  # noqa: E402
from src.generate_data import write_all  # noqa: E402


@pytest.fixture(scope="session")
def cfg():
    return load_config()


@pytest.fixture(scope="session")
def data(cfg):
    if not LOG_PATH.exists():
        write_all(cfg)
    log, truth = load_log(), load_truth()
    train, test = split_by_time(log, cfg)
    return dict(log=log, truth=truth, train=train, test=test)


@pytest.fixture(scope="session")
def models(cfg, data):
    """(naive, censor_aware) fitted on the training weeks only."""
    return DemandModel(cfg, False).fit(data["train"]), DemandModel(cfg, True).fit(data["train"])
