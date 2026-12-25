"""LOFT Sequential ATA V2: hard and soft control tests. Run: python -m pytest test_loft_v2_soft.py.

Test length, enemies, bundles and overlap stay hard; content and statistical targets may miss within a cap.
"""

from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from loft_v2_engine import AssemblySettings, SequentialAssembler, auto_generate_difficulty_categories
from loft_v2_solver import assemble_forms_with_cpsat, audit_form, bundle_members, validate_item_bank

HERE = Path(__file__).resolve().parent
APP = str(HERE / 'LOFT Sequential ATA -OR-Tools CP-SAT_V2.py')
SOFT = dict(soft_constraints=True, soft_content_max=1, soft_stat_max=1.0)


@pytest.fixture
def bank():
    """Domain A has 2 items, B has 6; b runs from -1 to 1. X1+X2 are a bundle; I0 and I2 are enemies."""
    return validate_item_bank(pd.DataFrame({
        'item_id': [f'I{i}' for i in range(8)] + ['X1', 'X2'], 'domain': ['A', 'A'] + ['B'] * 6 + ['C', 'C'],
        'rasch_b': [-1., -.6, -.3, 0., .2, .5, .8, 1., .1, .3], 'pvalue': [.6] * 10, 'point_biserial': [.3] * 10,
        'enemy_ids': ['I2'] + [''] * 9, 'bundle_id': [''] * 8 + ['X', 'X']}))


def solve(bank, **config):
    return assemble_forms_with_cpsat(bank, dict(dict(test_length=4, time_limit=5), **config))


def statuses(bank, result, **config):
    rows = audit_form(bank, result['selected_forms'][0], dict(dict(test_length=4), **config))
    return {r['constraint']: r['status'] for r in rows}


def test_content_miss_is_capped_reported_and_last_resort(bank):
    three_a = dict(domain_constraints={'A': {'min': 3, 'max': 4}})         # only two A items exist
    assert solve(bank, **three_a)['status'] == 'Infeasible'
    r = solve(bank, **three_a, **SOFT)
    assert r['status'] == 'Feasible' and r['strategy'] == 'soft targets' and r['soft_miss'] == 1
    assert {'I0', 'I1'} <= set(r['selected_forms'][0])
    assert statuses(bank, r, **three_a, **SOFT)['domain = A'] == 'Soft miss'
    assert statuses(bank, r, **three_a)['domain = A'] == 'Fail'             # the same form under hard rules
    assert solve(bank, **{'domain_constraints': {'A': {'min': 4, 'max': 4}}}, **SOFT)['status'] == 'Infeasible'
    # A reachable target is never missed for extra information.
    reachable = dict(domain_constraints={'A': {'min': 2, 'max': 2}})
    hard, soft = solve(bank, **reachable), solve(bank, **reachable, **SOFT)
    assert soft['selected_forms'] == hard['selected_forms'] and soft['soft_miss'] == 0


def test_statistical_miss_is_capped(bank):
    base = dict(apply_mean_diff=True, mean_diff_target=1.0, mean_diff_tolerance=.2)   # highest possible mean b is .65
    assert solve(bank, **base, **SOFT)['status'] == 'Feasible'
    r = solve(bank, **base, **SOFT)
    mean = bank[bank.item_id.isin(r['selected_forms'][0])].rasch_b.mean()
    assert .6 - 1e-9 <= mean < .8 and statuses(bank, r, **base, **SOFT)['Mean Rasch b'] == 'Soft miss'
    assert mean == pytest.approx(.625)                                      # the closest form, not the most informative
    assert solve(bank, **base, **dict(SOFT, soft_stat_max=.5))['status'] == 'Infeasible'


def test_length_enemies_bundles_and_overlap_stay_hard(bank):
    want = dict(enemy_check=True, domain_constraints={'A': {'min': 2, 'max': 4}, 'C': {'min': 1, 'max': 1}})
    r = solve(bank, **want, **SOFT)                                         # one C item would split the bundle
    ids = set(r['selected_forms'][0])
    assert len(ids) == 4 and not {'I0', 'I2'} <= ids and len(ids & {'X1', 'X2'}) in (0, 2)
    rows = statuses(bank, r, **want, **SOFT)
    assert {rows[k] for k in ('Test length', 'Enemy pairs', 'Bundles complete (all-or-nothing)')} == {'Pass'}
    previous = [{'selected_items': solve(bank)['selected_forms'][0]}]
    small = bank[bank.item_id.isin(previous[0]['selected_items'])].reset_index(drop=True)
    assert solve(small, previous_forms=previous, max_overlap=.3, **SOFT)['status'] == 'Infeasible'
    assert solve(bank, bundle_constraints={'min_bundles': 2}, **SOFT)['status'] == 'Infeasible'
    enemies = bank[bank.item_id.isin(['I0', 'I2', 'I3', 'I4'])].reset_index(drop=True)
    assert solve(enemies, enemy_check=True, **SOFT)['status'] == 'Infeasible'


@pytest.mark.parametrize('bad', [dict(soft_content_max=-1), dict(soft_content_max=.5), dict(soft_stat_max=float('nan'))])
def test_invalid_soft_limits_are_rejected(bank, bad):
    with pytest.raises(ValueError):
        solve(bank, **dict(SOFT, **bad))


@pytest.fixture(scope='module')
def pool():
    return validate_item_bank(pd.read_csv(HERE / 'loft_sample_item_pool.csv', dtype={'item_id': str, 'bundle_id': str}))


def run(pool, soft, tif=2.0, n_forms=4):
    solver = dict(test_length=10, time_limit=5, enemy_check=True, apply_mean_diff=True, mean_diff_target=0.,
                  mean_diff_tolerance=.2, difficulty_categories=auto_generate_difficulty_categories(pool, 10),
                  eval_points=dict(theta_low=-1., theta_mid=0., theta_high=1., tif_low=1.5, tif_mid=tif, tif_high=1.5),
                  tif_tolerance=dict(tif=.2, tcc=.5), **(SOFT if soft else {}))
    assembler = SequentialAssembler(pool, AssemblySettings(
        test_length=10, n_forms=n_forms, solver_config=solver, pool_rules=dict(test_length=10, multiplier=5),
        sampling_attempts=3, seed=3))
    return assembler, assembler.run()


def test_sequential_soft_run_keeps_hard_controls(pool):
    hard, result = run(pool, False, tif=2.6)            # 10 items cannot give 2.4 with these difficulty bins
    assert not result['ok'] and not hard.forms
    soft, result = run(pool, True, tif=2.6)
    assert result['ok'] and len(soft.forms) == 4
    for form in soft.forms:
        ids = set(form['selected_items'])
        assert len(ids) == 10 and form['soft_miss'] > 0
        assert not [r for r in form['audit'] if r['status'] == 'Fail']
        assert [r for r in form['audit'] if r['status'] == 'Soft miss']
        assert all(pool.loc[rows, 'item_id'].isin(ids).nunique() == 1 for rows in bundle_members(pool).values())
    assert max(soft.tracker.counts) <= max(soft.tracker.limits)


def test_reachable_targets_give_the_same_forms_with_or_without_soft(pool):
    hard, soft = run(pool, False)[0], run(pool, True)[0]
    assert [f['selected_items'] for f in hard.forms] == [f['selected_items'] for f in soft.forms]
    assert all(f['soft_miss'] == 0 and all(r['status'] == 'Pass' for r in f['audit']) for f in soft.forms)


def widget(app, kind, label):
    return next(w for w in getattr(app, kind) if w.label == label)


def test_dashboard_reports_soft_misses():
    app = AppTest.from_file(APP, default_timeout=120).run()
    widget(app, 'checkbox', 'Use built-in sample pool').check().run()
    widget(app, 'number_input', 'TIF Target').set_value(2.75).run()
    widget(app, 'button', '🚀 Run All Forms').click().run()
    assert not app.exception and len(app.session_state['cpsat_forms']) == 3
    assert any('soft limits' in w.value for w in app.warning)
    assert all('soft miss' in r['Constraint Check'] for r in app.session_state['cpsat_overview_rows'])
    widget(app, 'checkbox', 'Allow small misses on content and statistical targets').uncheck().run()
    widget(app, 'number_input', 'Maximum Sampling Attempts per Form').set_value(1).run()
    widget(app, 'button', '🚀 Run All Forms').click().run()
    assert not app.exception and not app.session_state['cpsat_forms'] and app.error


def test_dashboard_default_targets_have_no_misses():
    app = AppTest.from_file(APP, default_timeout=120).run()
    widget(app, 'checkbox', 'Use built-in sample pool').check().run()
    widget(app, 'button', '🚀 Run All Forms').click().run()
    assert not app.exception and any('checks pass across 3 form(s)' in s.value for s in app.success)
