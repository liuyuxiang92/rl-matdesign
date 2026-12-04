"""Direct YAML search: no diagnostic jobs, fixed budget, independent validation."""
import json
import pytest
import yaml
from rl_matdesign.config_schema import ConfigError
from rl_matdesign.hpo.spec import load_plan
from rl_matdesign.hpo.controller import Campaign, CampaignError
from rl_matdesign.hpo.algorithm_profiles import resolve_parameters
from rl_matdesign.hpo.domain import minimum_training_budget, training_budget_preflight
from rl_matdesign.hpo.artifacts import read_json
from tests.test_hpo_v2_controller import ReusableRunner


def source(tmp_path, method='a2c'):
    scene = {'properties': [{'name': 'energy', 'direction': 'min'}],
             'pg_warmup_eps': 0, 'pg_batch_eps': 2, 'dqn_warmup_eps': 4,
             'dqn_batch_size': 2, 'dqn_target_update_freq': 2}
    (tmp_path / 'scene.yaml').write_text(yaml.safe_dump(scene))
    key = 'pg_lr_actor' if method == 'a2c' else 'dqn_lr'
    data = {'workflow': 'joint_search', 'base_config': 'scene.yaml', 'method': method,
            'evaluation': {'threshold': 0, 'quality_scale': 1},
            'training': {'repeats': 2, 'budget': {'unique': 16},
                         'parameter_ranges': {key: {'type': 'categorical', 'choices': [.001, .002]}},
                         'search': {'trials_per_round': 3, 'startup_random_trials': 2}}}
    p = tmp_path / 'hpo.yaml'
    p.write_text(yaml.safe_dump(data))
    return p, data


@pytest.mark.parametrize('method', ['a2c', 'dqn-mc', 'dqn-bootstrap'])
def test_partial_ranges_use_scenario_values(tmp_path, method):
    path, data = source(tmp_path, method)
    plan = load_plan(path)
    assert set(plan['search_space']) == set(data['training']['parameter_ranges'])
    assert plan['objective']['normalization'] == {'kind': 'sigmoid', 'scale': 1.}
    params = {key: spec['choices'][0] for key, spec in plan['search_space'].items()}
    resolved = resolve_parameters(plan, params, 16)
    assert resolved['train_budget'] == 16
    assert minimum_training_budget(plan, {'episode_steps': 1}) <= 16
    assert training_budget_preflight(plan, params, 16, {'episode_steps': 1})['eligible']
    if method != 'a2c':
        assert resolved['dqn_warmup_eps'] == 4
        assert resolved['dqn_num_train_eps'] == 12


@pytest.mark.parametrize('mutation,match', [
    (lambda d: d['training'].update(parameter_ranges={}), 'nonempty'),
    (lambda d: d['training']['search'].update(max_rounds=2), 'inactive'),
    (lambda d: d.update(generation={}), 'inactive'),
    (lambda d: d['evaluation'].pop('quality_scale'), 'quality_scale'),
    (lambda d: d['evaluation'].update(quality_scale=0), 'quality_scale'),
    (lambda d: d['training']['budget'].update(max_unique=32), 'Unknown fields'),
    (lambda d: d['training']['parameter_ranges'].update(dqn_lr={'type':'categorical','choices':[.001]}), 'not active'),
])
def test_invalid_or_inactive_options(tmp_path, mutation, match):
    path, data = source(tmp_path)
    mutation(data)
    path.write_text(yaml.safe_dump(data))
    with pytest.raises(ConfigError, match=match):
        load_plan(path)


@pytest.mark.parametrize('method', ['a2c', 'dqn-mc', 'dqn-bootstrap'])
def test_real_optuna_search_validation_and_resume(tmp_path, monkeypatch, method):
    path, _ = source(tmp_path, method)
    plan = load_plan(path)
    monkeypatch.setattr('rl_matdesign.hpo.controller.package_digest', lambda: 'joint-test')
    runner = ReusableRunner()
    run = Campaign(plan, tmp_path/'out', runner=runner, domain={'size':None,'episode_steps':1})
    def forbidden(*args, **kwargs):
        pytest.fail('diagnostic, budget scan or generation must not run')
    for name in ('run_ranges', 'run_train_budget', 'run_generation', 'scan'):
        monkeypatch.setattr(run, name, forbidden)
    assert run.run()['status'] == 'COMPLETED'
    assert {p.stem for p in (run.out/'stages').glob('*.json')} == {'train-search'}
    result = read_json(run.stage_path('train-search'))
    assert len(result['studies'][0]['results']) == 3
    assert all(c['budget'] == 16 and c['phase'] == 'train' for c in runner.calls)
    assert set(plan['training_search']['seeds']).isdisjoint(plan['training_search']['validation_seeds'])
    assert all(r['seeds'] == plan['training_search']['validation_seeds'] for r in result['results'])
    assert result['selection']['convergence_status'] == 'FIXED_BUDGET_NOT_ASSESSED'
    before = len(runner.calls)
    assert run.run()['status'] == 'COMPLETED'
    assert len(runner.calls) == before
    assert (run.out/'selection.json').exists()
    with pytest.raises(CampaignError):
        run.run('ranges')


def test_cli_plan_only_schedules_search(tmp_path, capsys, monkeypatch):
    from rl_matdesign.hpo.cli import main
    path, _ = source(tmp_path)
    monkeypatch.setattr('rl_matdesign.hpo.domain.design_space_info',
                        lambda plan, phases: {'size':None, 'episode_steps':1})
    assert main(['plan','--hpo-config',str(path)]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data['stages'] == ['train-search']
    assert data['budget_grids'] == {'train':[16]}


def test_resume_after_search_interruption(tmp_path, monkeypatch):
    path, _ = source(tmp_path)
    plan = load_plan(path)
    monkeypatch.setattr('rl_matdesign.hpo.controller.package_digest', lambda: 'joint-test')
    runner = ReusableRunner()
    calls = 0
    def interrupted(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 3:
            raise KeyboardInterrupt
        return runner(*args, **kwargs)
    domain = {'size':None,'episode_steps':1}
    run = Campaign(plan, tmp_path/'out', runner=interrupted, domain=domain)
    with pytest.raises(KeyboardInterrupt):
        run.run()
    assert read_json(run.out/'state.json')['status'] == 'INTERRUPTED'
    resumed = Campaign(plan, run.out, runner=runner, domain=domain)
    assert resumed.run()['status'] == 'COMPLETED'
    assert len(read_json(resumed.stage_path('train-search'))['studies'][0]['results']) == 3
    assert not resumed.stage_path('ranges').exists()


def test_no_feasible_search_is_not_a_winner(tmp_path, monkeypatch):
    path, _ = source(tmp_path)
    plan = load_plan(path)
    monkeypatch.setattr('rl_matdesign.hpo.controller.package_digest', lambda: 'joint-test')
    runner = ReusableRunner()
    def failed(*args, **kwargs):
        row = runner(*args, **kwargs)
        row.update(status='EFFICIENCY_LIMIT', eligible_for_selection=False, score=-1.)
        return row
    run = Campaign(plan, tmp_path/'out', runner=failed, domain={'size':None,'episode_steps':1})
    assert run.run()['status'] == 'NO_FEASIBLE_CONFIGURATION'
    assert not (run.out/'best_training.yaml').exists()
    assert all(c['seed'] in plan['training_search']['seeds'] for c in runner.calls)
