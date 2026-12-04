from copy import deepcopy
import pytest
import torch
from rl_matdesign.config_schema import resolve_config
from rl_matdesign.model import QRegressor, ValueNet
from tests.test_reward_calibration import _glassnet_cfg, StructureScorePredictor, pilot

@pytest.mark.parametrize('constructor', [
    lambda mode: ValueNet(state_dim=2, step_dim=2, value_normalization=mode),
    lambda mode: QRegressor(state_dim=2, step_dim=2, elem_dim=2, frac_dim=1, value_normalization=mode),
])
def test_property_only_has_plain_outputs_and_no_popart_updates(constructor):
    torch.manual_seed(17);plain=constructor('none')
    torch.manual_seed(17);calibrated=constructor('property_only')
    before=deepcopy(calibrated.state_dict());targets=torch.tensor([-200., 100., 500.])
    assert calibrated.value_normalizer is None
    assert torch.equal(calibrated.update_value_normalization(targets),targets)
    for key,value in before.items():
        assert torch.equal(value,calibrated.state_dict()[key])
        assert torch.equal(value,plain.state_dict()[key])
    args=[torch.randn(4,2),torch.randn(4,2)]
    if isinstance(plain,QRegressor):args += [torch.randn(4,2),torch.randn(4,1)]
    assert torch.equal(plain(*args),calibrated(*args))

def test_property_only_and_popart_have_identical_calibrated_rewards():
    cfg=_glassnet_cfg();other=deepcopy(cfg);other['value_normalization']='property_only'
    assert resolve_config(other).config['value_normalization']=='property_only'
    a=StructureScorePredictor(cfg,seed=0);b=StructureScorePredictor(other,seed=0)
    candidates=[{'T3':1200.,'CTE':4e-6,'Tg':753.},{'T3':1400.,'CTE':6e-6,'Tg':793.}]
    observations=pilot(a,candidates)
    assert a.fit_reward_calibration(observations)==b.fit_reward_calibration(observations)
    for x in candidates+[{'T3':2100.,'CTE':4e-6,'Tg':800.}]:
        assert a.predict(x)[0]==b.predict(x)[0]
        assert a.reward_details(x)==b.reward_details(x)


def test_property_only_cli_choice():
    from rl_matdesign.experiment import parse_args
    assert parse_args(["--config", "config.yaml", "--out", "run", "--value-normalization", "property_only"]).value_normalization == "property_only"
