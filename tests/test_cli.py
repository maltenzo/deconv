"""The `deconv` command line, end to end on the synthetic atlas, as the pipeline chains it: validate →
build-reference → metacells → prepare-bulk → simulate → run (every method) → evaluate → merge → plot, with a user
benchmark of each kind (`order` read from metacell weights), a pair skipped by its requirements and one whose
estimate is invalid. Plus the failure paths: bad input exits 2, a method that is not applicable is recorded as
skipped and one that raises as failed, while `run` exits 0.

Commands run in-process (`main([...])`); one test runs the installed `deconv` entry point. Every file is written
under a temporary directory; the session fixtures of conftest.py are not used.
"""

import json
import shutil
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from deconv import Reference, methods, synthetic
from deconv.cli import KILLED, NOT_EVALUATED, main
from deconv.evaluation import Benchmark, Results

ALL = methods.names()
SMALL = dict(n_genes=300, cells_per_type=100)
MIN_CELLS = '50'


def run(*argv):
    return main([str(a) for a in argv])


def tsv(path):
    return pd.read_csv(path, sep='\t', dtype={'sample': str, 'bulk_id': str}, float_precision='round_trip')


def status(path):
    return json.loads(open(path).read())


# --- inputs on disk ----------------------------------------------------------------------------------------------

USER = {'b1': 'truth', 'b2': 'expected', 'b3': 'order', 'b4': 'pairs'}     # user bulks with a benchmark


def _write_inputs(d):
    """Atlas, user bulks with a ground truth of each kind and one bulk of a single sample without one (b5), groups,
    keys and a samplesheet."""
    pytest.importorskip('anndata')
    synthetic.atlas(**SMALL).write_h5ad(d / 'atlas.h5ad')
    ref = synthetic.reference(**SMALL)
    bulk, truth = synthetic.mixtures(ref, n=4, seed=3)
    (bulk * 10).round().rename_axis('gene').to_csv(d / 'bulk1.tsv', sep='\t')
    t = truth.rename_axis('cell_type').reset_index().melt(id_vars='cell_type', var_name='sample',
                                                          value_name='fraction')
    t[['sample', 'cell_type', 'fraction']].to_csv(d / 'truth1.tsv', sep='\t', index=False)
    pd.DataFrame({'sample': bulk.columns, 'group': ['stele', 'cortex', 'stele', 'epidermis']}) \
        .to_csv(d / 'expected2.csv', index=False)
    (d / 'order3.tsv').write_text('series\tposition\tsample\n' + ''.join(
        f'root\t{i}\tsample_{i}\n' for i in range(1, 5)))
    (d / 'pairs4.tsv').write_text('pair\tcondition\tsample\np1\tA\tsample_1\np1\tB\tsample_2\n'
                                  'p2\tA\tsample_3\np2\tB\tsample_4\n')
    (bulk * 10).round().iloc[:, :1].rename_axis('gene').to_csv(d / 'bulk5.tsv', sep='\t')
    pd.DataFrame({'cell_type': list(synthetic.ROOT_GROUPS), 'group': list(synthetic.ROOT_GROUPS.values())}) \
        .to_csv(d / 'groups.tsv', sep='\t', index=False)
    (d / 'keys.json').write_text(json.dumps({'cell_type_key': 'cell_type', 'sample_key': 'sample',
                                             'counts_layer': 'counts', 'latent_key': 'X_latent'}))
    pd.DataFrame({'bulk_id': ['b1', 'b2', 'b3', 'b4', 'b5'],
                  'counts': ['bulk1.tsv'] * 4 + ['bulk5.tsv'], 'platform': ['rnaseq', '', '', '', ''],
                  'gene_id_type': [''] * 5, 'benchmark_kind': ['truth', 'expected', 'order', 'pairs', ''],
                  'truth': ['truth1.tsv', 'expected2.csv', 'order3.tsv', 'pairs4.tsv', '']}) \
        .to_csv(d / 'samplesheet.csv', index=False)


@pytest.fixture(scope='module')
def pipeline(tmp_path_factory):
    """Runs the whole chain once in a temporary directory; returns the directory. Tests only read it."""
    d = tmp_path_factory.mktemp('pipeline')
    _write_inputs(d)
    codes = {}
    codes['validate'] = run('validate', '--samplesheet', d / 'samplesheet.csv', '--reference', d / 'atlas.h5ad',
                            '--keys', d / 'keys.json', '--groups', d / 'groups.tsv', '--min-cells', MIN_CELLS,
                            '--out', d / 'samplesheet.validated.csv', '--manifest', d / 'input_manifest.json')
    codes['build-reference'] = run('build-reference', '--atlas', d / 'atlas.h5ad', '--cell-type-key', 'cell_type',
                                   '--sample-key', 'sample', '--layer', 'counts', '--min-cells', MIN_CELLS,
                                   '--cells-per-type', 60, '--groups', d / 'groups.tsv', '--seed', 1,
                                   '--out', d / 'reference')
    codes['metacells'] = run('metacells', '--atlas', d / 'atlas.h5ad', '--reference', d / 'reference',
                             '--latent-key', 'X_latent', '--cells-per-metacell', 25, '--maturity-key', 'maturity',
                             '--seed', 0, '--out', d / 'reference_mc')
    sheet = pd.read_csv(d / 'samplesheet.validated.csv', dtype=str, keep_default_na=False)
    for bid, counts in zip(sheet['bulk_id'], sheet['counts']):
        codes[f'prepare-bulk {bid}'] = run('prepare-bulk', '--counts', counts, '--reference', d / 'reference',
                                           '--min-overlap', 0.5, '--out', d / f'{bid}.bulk.parquet',
                                           '--report', d / f'{bid}.overlap.tsv')
    codes['simulate profiles'] = run('simulate', '--reference', d / 'reference', '--kind', 'profiles', '--n', 4,
                                     '--seed', 0, '--out', d / 'simulated_profiles')
    codes['simulate cells'] = run('simulate', '--reference', d / 'reference', '--kind', 'cells', '--n', 4,
                                  '--cells-per-mixture', 400, '--seed', 0, '--out', d / 'simulated_cells')
    # BUILD_METACELLS runs again on the own reference of simulated_cells (D10)
    codes['metacells cells'] = run('metacells', '--atlas', d / 'atlas.h5ad', '--reference',
                                   d / 'simulated_cells' / 'reference', '--latent-key', 'X_latent',
                                   '--cells-per-metacell', 25, '--out', d / 'cells_mc' / 'reference_mc')
    bulks = {bid: d / f'{bid}.bulk.parquet' for bid in sheet['bulk_id']}
    bulks |= {'simulated_profiles': d / 'simulated_profiles', 'simulated_cells': d / 'simulated_cells'}
    refs = {bid: d / 'reference_mc' for bid in bulks} | {'simulated_cells': d / 'cells_mc' / 'reference_mc'}
    # a bulk with a sample that is all zero, as no checked input can be: the estimate of that sample sums to 0
    z = pd.read_parquet(d / 'b1.bulk.parquet')
    z['sample_2'] = 0.0
    z.to_parquet(d / 'z.bulk.parquet', index=False)
    (d / 'runs').mkdir()
    planned = []
    for bid in bulks:
        for m in ALL:
            planned.append({'bulk_id': bid, 'method': m})
            codes[f'run {bid} {m}'] = run('run', '--method', m, '--reference', refs[bid], '--bulk', bulks[bid],
                                          '--out', d / 'runs' / f'{bid}.{m}')
    planned.append({'bulk_id': 'z', 'method': 'metacells_l1'})
    codes['run z metacells_l1'] = run('run', '--method', 'metacells_l1', '--reference', d / 'reference_mc',
                                      '--bulk', d / 'z.bulk.parquet', '--out', d / 'runs' / 'z.metacells_l1')
    r = d / 'runs'
    benchmarks = list(USER.items()) + [('simulated_profiles', None), ('simulated_cells', None)]
    for bid, kind in benchmarks:
        bench = ['--benchmark', bulks[bid]] + (['--truth', sheet.set_index('bulk_id').at[bid, 'truth'],
                                                '--kind', kind] if kind else [])
        codes[f'evaluate {bid}'] = run('evaluate', *bench, '--reference', refs[bid],
                                       '--fractions', *sorted(r.glob(f'{bid}.*.fractions.tsv')),
                                       '--info', *sorted(r.glob(f'{bid}.*.info.json')),
                                       *sorted(r.glob(f'{bid}.*.weights.parquet')),
                                       '--out', r / f'{bid}.metrics.tsv')
    (d / 'planned.json').write_text(json.dumps(planned))
    (d / 'planned_benchmarks.json').write_text(json.dumps([b for b, _ in benchmarks]))
    (d / 'skipped.json').write_text(json.dumps([]))
    codes['merge fractions'] = run('merge', '--fractions', *sorted(r.glob('*.fractions.tsv')),
                                   '--status', *sorted(r.glob('*.status.json')), '--planned', d / 'planned.json',
                                   '--skipped', d / 'skipped.json', '--out', d / 'fractions.tsv',
                                   '--status-out', d / 'methods_status.tsv')
    codes['merge metrics'] = run('merge', '--metrics', *sorted(r.glob('*.metrics.tsv')),
                                 '--evaluate-status', *sorted(r.glob('*.evaluate_status.json')),
                                 '--planned', d / 'planned_benchmarks.json',
                                 '--out', d / 'metrics.tsv', '--summary', d / 'summary.tsv',
                                 '--status-out', d / 'evaluate_status.tsv')
    try:
        import matplotlib  # noqa: F401
        codes['plot'] = run('plot', '--fractions', d / 'fractions.tsv', '--out', d / 'plots')
    except ImportError:
        pass
    (d / 'codes.json').write_text(json.dumps(codes))
    return d


def test_every_command_exits_0(pipeline):
    codes = json.loads((pipeline / 'codes.json').read_text())
    assert {k: v for k, v in codes.items() if v != 0} == {}
    assert len(codes) > 4 * len(ALL)


def test_validate_outputs(pipeline):
    sheet = pd.read_csv(pipeline / 'samplesheet.validated.csv', dtype=str, keep_default_na=False)
    assert list(sheet.columns) == ['bulk_id', 'counts', 'platform', 'gene_id_type', 'benchmark_kind', 'truth']
    assert all(p.startswith('/') for p in list(sheet['counts']) + [t for t in sheet['truth'] if t])
    assert sheet.set_index('bulk_id').at['b5', 'truth'] == ''
    m = json.loads((pipeline / 'input_manifest.json').read_text())
    assert m['bulks']['b1']['n_samples'] == 4 and m['bulks']['b1']['n_genes'] == 300
    roles = {f['role'] for f in m['files']}
    assert {'samplesheet', 'atlas', 'groups', 'counts:b1', 'truth:b1', 'truth:b2'} <= roles
    assert all(len(f['sha256']) == 64 and f['size'] > 0 for f in m['files'])


def test_build_reference_outputs(pipeline):
    meta = json.loads((pipeline / 'reference' / 'metadata.json').read_text())
    assert meta['has_cells'] and not meta['has_metacells'] and meta['n_samples'] == 3
    assert meta['provenance']['seed'] == 1 and meta['provenance']['cells_per_type'] == 60
    assert meta['groups'] == synthetic.ROOT_GROUPS
    s = tsv(pipeline / 'reference_summary.tsv')
    assert list(s.columns) == ['cell_type', 'n_cells', 'n_samples', 'rna_fraction', 'kept']
    assert s['kept'].all() and np.isclose(s['rna_fraction'].sum(), 1) and (s['n_cells'] == 100).all()
    ref = Reference.load(pipeline / 'reference')
    assert (pd.Series(ref.cells.cell_type).value_counts() == 60).all()


def test_metacells_writes_a_new_directory_and_keeps_provenance(pipeline):
    src = json.loads((pipeline / 'reference' / 'metadata.json').read_text())
    meta = json.loads((pipeline / 'reference_mc' / 'metadata.json').read_text())
    assert not src['has_metacells'] and meta['has_metacells']
    assert not (pipeline / 'reference' / 'metacells').exists()
    p = meta['provenance']
    assert {k: v for k, v in p.items() if k != 'metacells'} == src['provenance']
    assert p['metacells']['latent_key'] == 'X_latent' and p['metacells']['seed'] == 0
    mc = Reference.load(pipeline / 'reference_mc').metacells
    assert {'cell_type', 'n_cells', 'z0', 'z1', 'z2', 'maturity'} <= set(mc.meta.columns)
    assert mc.meta['maturity'].between(0, 1).all()
    # the simulated_cells reference: metacells only from its own samples
    cm = json.loads((pipeline / 'cells_mc' / 'reference_mc' / 'metadata.json').read_text())
    assert cm['samples'] == ['m1', 'm2'] and cm['provenance']['metacells']['samples'] == ['m1', 'm2']
    assert cm['provenance']['simulate'] == {'held_out_samples': ['m3']}


def test_prepare_bulk_outputs(pipeline):
    o = tsv(pipeline / 'b1.overlap.tsv')
    assert list(o.columns) == ['bulk_id', 'n_genes_input', 'n_genes_mapped', 'n_genes_shared',
                               'fraction_of_reference', 'n_samples']
    assert o.iloc[0].tolist() == ['b1', 300, 300, 300, 1.0, 4]
    b = pd.read_parquet(pipeline / 'b1.bulk.parquet')
    assert list(b.columns) == ['gene', 'sample_1', 'sample_2', 'sample_3', 'sample_4'] and len(b) == 300


def test_simulate_outputs(pipeline):
    for name, has_ref in [('simulated_profiles', False), ('simulated_cells', True)]:
        meta = json.loads((pipeline / name / 'benchmark.json').read_text())
        assert meta['name'] == name and meta['kind'] == 'truth' and meta['has_reference'] is has_ref
        assert meta['provenance']['seed'] == 0 and meta['provenance']['n'] == 4
        assert meta['samples'] == [f'mixture_{i}' for i in range(4)]
        assert list(tsv(pipeline / name / 'truth.tsv').columns) == ['sample', 'cell_type', 'fraction']
    meta = json.loads((pipeline / 'simulated_cells' / 'benchmark.json').read_text())
    assert meta['provenance']['held_out_samples'] == ['m3']


def test_run_outputs_and_statuses(pipeline):
    r = pipeline / 'runs'
    for bid in ['b1', 'simulated_cells']:
        for m in ALL:
            s = status(r / f'{bid}.{m}.status.json')
            assert set(s) >= {'bulk_id', 'method', 'status', 'message'} and s['bulk_id'] == bid
            expected = 'failed' if m == 'bayesprism' and not shutil.which('Rscript') else 'ok'
            assert s['status'] == expected, (m, s['message'])
            if s['status'] != 'ok':
                assert not (r / f'{bid}.{m}.fractions.tsv').exists()
                continue
            fr = tsv(r / f'{bid}.{m}.fractions.tsv')
            assert fr.columns[0] == 'cell_type' and len(fr) == 12
            assert np.allclose(fr.drop(columns='cell_type').sum(), 1)
            info = json.loads((r / f'{bid}.{m}.info.json').read_text())
            assert info['method'] == m and info['deconv_version'] and info['run_time_s'] >= 0
            assert info['n_genes'] > 0 and 'params' in info
            has_w = (r / f'{bid}.{m}.weights.parquet').exists()
            assert has_w == methods.spec(m).returns_metacell_weights
            if has_w:
                w = pd.read_parquet(r / f'{bid}.{m}.weights.parquet')
                assert w.columns[0] == 'metacell' and info['weights_file'] == f'{bid}.{m}.weights.parquet'


def test_evaluate_outputs(pipeline):
    r = pipeline / 'runs'
    for bid, kind in [('b1', 'truth'), ('b2', 'expected'), ('simulated_cells', 'truth')]:
        m = tsv(r / f'{bid}.metrics.tsv')
        assert list(m.columns) == ['benchmark', 'kind', 'method', 'sample', 'metric', 'value']
        assert set(m['benchmark']) == {bid} and set(m['kind']) == {kind}
        ok = {p.name.split('.')[-3] for p in r.glob(f'{bid}.*.fractions.tsv')}
        assert set(m['method']) == ok
        s = status(r / f'{bid}.evaluate_status.json')
        assert s['benchmark'] == bid and s['failed'] == [] and sorted(s['scored']) == sorted(ok)
    m = tsv(r / 'b1.metrics.tsv')
    assert {'rmse', 'pearson', 'rmse_groups'} <= set(m['metric'])
    nnls = m[(m['method'] == 'nnls_markers') & (m['metric'] == 'rmse')]['value']
    assert (nnls < 0.01).all()      # the user bulk is an exact mixture


def test_merge_outputs(pipeline):
    fr = tsv(pipeline / 'fractions.tsv')
    assert list(fr.columns) == ['bulk_id', 'sample', 'method', 'cell_type', 'fraction']
    assert np.allclose(fr.groupby(['bulk_id', 'method', 'sample'])['fraction'].sum(), 1)
    st = tsv(pipeline / 'methods_status.tsv')
    assert list(st.columns) == ['bulk_id', 'method', 'status', 'reason']
    assert len(st) == len(json.loads((pipeline / 'planned.json').read_text()))
    assert set(st['status']) <= {'ok', 'skipped', 'failed'}
    ok = st[st['status'] == 'ok']
    assert set(zip(ok['bulk_id'], ok['method'])) == set(zip(fr['bulk_id'], fr['method']))
    metrics = tsv(pipeline / 'metrics.tsv')
    assert set(metrics['benchmark']) == set(USER) | {'simulated_profiles', 'simulated_cells'}
    summary = pd.read_csv(pipeline / 'summary.tsv', sep='\t', index_col='method')
    wide = metrics.pivot(index=['benchmark', 'kind', 'method', 'sample'], columns='metric', values='value')
    expected = Results(wide.reset_index().rename_axis(columns=None)).summary()
    pd.testing.assert_frame_equal(summary, expected.rename_axis('method'), check_names=False)
    es = tsv(pipeline / 'evaluate_status.tsv')
    assert list(es.columns) == ['benchmark', 'method', 'message']
    # only the order benchmark has failures: methods without metacell weights cannot read maturity there
    assert set(es['benchmark']) == {'b3'} and not es['method'].isna().any()


def test_order_is_read_from_metacell_weights(pipeline):
    r = pipeline / 'runs'
    m = tsv(r / 'b3.metrics.tsv')
    assert set(m['kind']) == {'order'} and set(m['metric']) == {'spearman'} and set(m['sample']) == {'root'}
    s = status(r / 'b3.evaluate_status.json')
    weighted = {n for n in ALL if methods.spec(n).returns_metacell_weights}
    assert set(s['scored']) == set(m['method']) == weighted
    # the other methods would read maturity from a 'meristem' group, which the synthetic groups do not have
    assert all('meristem' in f['message'] for f in s['failed'])
    assert {f['method'] for f in s['failed']} == {p.name.split('.')[-3] for p in r.glob('b3.*.fractions.tsv')} \
        - weighted


def test_pairs_benchmark(pipeline):
    m = tsv(pipeline / 'runs' / 'b4.metrics.tsv')
    assert set(m['kind']) == {'pairs'} and set(m['sample']) == {'p1', 'p2'} and 'sum_abs_diff' in set(m['metric'])
    assert status(pipeline / 'runs' / 'b4.evaluate_status.json')['failed'] == []


def test_skipped_and_invalid_pairs_in_the_chain(pipeline):
    st = tsv(pipeline / 'methods_status.tsv').set_index(['bulk_id', 'method'])
    assert st.loc[('b5', 'bisque'), 'status'] == 'skipped'                 # one bulk sample: unmet requirement
    assert 'at least 2 bulk samples' in st.loc[('b5', 'bisque'), 'reason']
    assert st.loc[('z', 'metacells_l1'), 'status'] == 'failed'             # sample_2 sums to 0
    assert "invalid estimate: sample(s) ['sample_2 (0)'] do not sum to 1" in st.loc[('z', 'metacells_l1'), 'reason']
    assert not (pipeline / 'runs' / 'z.metacells_l1.fractions.tsv').exists()


def test_plot_outputs(pipeline):
    pytest.importorskip('matplotlib')
    for bid in ['b1', 'simulated_profiles']:
        for m in ['nnls_markers', 'metacells_l1']:
            for ext in ('pdf', 'png'):
                assert (pipeline / 'plots' / bid / f'{m}.{ext}').stat().st_size > 0


# --- same seed, same output ----------------------------------------------------------------------------------------

def _same_dir(a, b):
    fa = sorted(p.relative_to(a) for p in a.rglob('*') if p.is_file())
    assert fa == sorted(p.relative_to(b) for p in b.rglob('*') if p.is_file())
    for f in fa:
        if f.suffix == '.parquet':
            pd.testing.assert_frame_equal(pd.read_parquet(a / f), pd.read_parquet(b / f))
        else:
            assert (a / f).read_bytes() == (b / f).read_bytes(), f


def test_same_seed_same_output(pipeline, tmp_path):
    d = pipeline
    assert run('build-reference', '--atlas', d / 'atlas.h5ad', '--cell-type-key', 'cell_type', '--sample-key',
               'sample', '--min-cells', MIN_CELLS, '--cells-per-type', 60, '--groups', d / 'groups.tsv',
               '--seed', 1, '--out', tmp_path / 'reference') == 0
    meta = json.loads((tmp_path / 'reference' / 'metadata.json').read_text())
    meta['provenance']['atlas'] = json.loads((d / 'reference' / 'metadata.json').read_text())['provenance']['atlas']
    meta['provenance']['groups'] = str(d / 'groups.tsv')
    (tmp_path / 'reference' / 'metadata.json').write_text(json.dumps(meta, indent=2, ensure_ascii=False) + '\n')
    _same_dir(d / 'reference', tmp_path / 'reference')
    assert run('metacells', '--atlas', d / 'atlas.h5ad', '--reference', d / 'reference', '--latent-key', 'X_latent',
               '--cells-per-metacell', 25, '--maturity-key', 'maturity', '--seed', 0,
               '--out', tmp_path / 'reference_mc') == 0
    _same_dir(d / 'reference_mc', tmp_path / 'reference_mc')
    assert run('simulate', '--reference', d / 'reference', '--kind', 'cells', '--n', 4, '--cells-per-mixture', 400,
               '--seed', 0, '--out', tmp_path / 'simulated_cells') == 0
    _same_dir(d / 'simulated_cells', tmp_path / 'simulated_cells')
    for m in ['dwls', 'confusable_pairs']:
        assert run('run', '--method', m, '--reference', d / 'reference_mc', '--bulk', d / 'b1.bulk.parquet',
                   '--out', tmp_path / f'b1.{m}') == 0
        assert (tmp_path / f'b1.{m}.fractions.tsv').read_bytes() == \
            (d / 'runs' / f'b1.{m}.fractions.tsv').read_bytes()
    # another seed changes what is random
    assert run('simulate', '--reference', d / 'reference', '--kind', 'profiles', '--n', 4, '--seed', 1,
               '--out', tmp_path / 'other') == 0
    assert not pd.read_parquet(tmp_path / 'other' / 'bulk.parquet').equals(
        pd.read_parquet(d / 'simulated_profiles' / 'bulk.parquet'))


# --- validate: bad input -------------------------------------------------------------------------------------------

def _validate(d, sheet, extra=()):
    sheet.to_csv(d / 'sheet.csv', index=False)
    return run('validate', '--samplesheet', d / 'sheet.csv', '--reference', d / 'atlas.h5ad', '--keys',
               d / 'keys.json', '--groups', d / 'groups.tsv', '--min-cells', MIN_CELLS, *extra,
               '--out', d / 'out.csv', '--manifest', d / 'manifest.json')


@pytest.fixture
def inputs(pipeline, tmp_path):
    for f in ['atlas.h5ad', 'bulk1.tsv', 'truth1.tsv', 'expected2.csv', 'groups.tsv', 'keys.json']:
        (tmp_path / f).symlink_to(pipeline / f)
    return tmp_path


def _sheet(**changes):
    row = {'bulk_id': 'b1', 'counts': 'bulk1.tsv', 'benchmark_kind': 'truth', 'truth': 'truth1.tsv'} | changes
    return pd.DataFrame([row])


def test_validate_passes(inputs):
    assert _validate(inputs, _sheet()) == 0


def test_validate_truth_label_typo(inputs, capsys):
    t = pd.read_csv(inputs / 'truth1.tsv', sep='\t')
    t['cell_type'] = t['cell_type'].replace({'Cortex': 'cortex'})
    t.to_csv(inputs / 'typo.tsv', sep='\t', index=False)
    assert _validate(inputs, _sheet(truth='typo.tsv')) == 2
    assert "did you mean 'Cortex'" in capsys.readouterr().err


def test_validate_expected_group_typo(inputs, capsys):
    pd.DataFrame({'sample': [f'sample_{i}' for i in range(1, 5)], 'group': ['stele', 'cortx', 'stele', 'stele']}) \
        .to_csv(inputs / 'exp.csv', index=False)
    assert _validate(inputs, _sheet(benchmark_kind='expected', truth='exp.csv')) == 2
    assert "did you mean 'cortex'" in capsys.readouterr().err


@pytest.mark.parametrize('change,message', [
    ({'bulk_id': 'simulated_cells'}, 'reserved'),
    ({'bulk_id': 'bad id'}, 'bulk_id may only'),
    ({'counts': 'missing.tsv'}, 'not found'),
    ({'truth': 'expected2.csv'}, 'needs the columns'),
    ({'benchmark_kind': 'order', 'truth': 'order.tsv', 'counts': 'three.tsv'}, 'not in the bulk'),
    ({'counts': 'dup.tsv'}, 'duplicated sample'),
    ({'counts': 'text.tsv'}, 'not finite numbers'),
    ({'truth': 'short.tsv'}, 'has no rows for bulk sample'),
    ({'counts': 'neg.tsv', 'benchmark_kind': '', 'truth': ''}, 'negative values'),
    ({'counts': 'zero.tsv', 'benchmark_kind': '', 'truth': ''}, "['z'] are all zero"),
])
def test_validate_bad_input(inputs, change, message, capsys):
    b = pd.read_csv(inputs / 'bulk1.tsv', sep='\t')
    b.iloc[:, :4].to_csv(inputs / 'three.tsv', sep='\t', index=False)
    (inputs / 'order.tsv').write_text('series\tposition\tsample\n' + ''.join(
        f's\t{i}\tsample_{i}\n' for i in range(1, 5)))
    (inputs / 'dup.tsv').write_text('gene\ts\ts\nG0000\t1\t2\n')
    (inputs / 'text.tsv').write_text('gene\ts\nG0000\tNA\n')
    (inputs / 'neg.tsv').write_text('gene\ts\nG0000\t-1\n')
    (inputs / 'zero.tsv').write_text('gene\ts\tz\nG0000\t3\t0\nG0001\t1\t0\n')
    t = pd.read_csv(inputs / 'truth1.tsv', sep='\t')
    t[t['sample'] != 'sample_4'].to_csv(inputs / 'short.tsv', sep='\t', index=False)
    assert _validate(inputs, _sheet(**change)) == 2
    assert message in capsys.readouterr().err


@pytest.mark.parametrize('keys,message', [
    ({'counts_layer': 'DROP'}, 'needs `counts_layer`'),
    ({'cell_type_key': 'celltype'}, 'obs has no column'),
    ({'counts_layer': 'raw'}, 'no layer'),
    ({'latent_key': 'X_umap'}, 'no obsm'),
])
def test_validate_bad_atlas_keys(inputs, keys, message, capsys):
    k = json.loads((inputs / 'keys.json').read_text()) | keys
    k = {a: b for a, b in k.items() if b != 'DROP'}
    (inputs / 'keys.json').unlink()
    (inputs / 'keys.json').write_text(json.dumps(k))
    assert _validate(inputs, _sheet()) == 2
    assert message in capsys.readouterr().err


def test_key_columns_that_are_not_labels_warn(pipeline):
    from deconv import _files
    with _files.Atlas(pipeline / 'atlas.h5ad') as atlas:
        with pytest.warns(UserWarning, match=r"obs\['maturity'\] does not look like labels: it is numeric; it has "
                                             r"\d+ distinct values"):
            atlas.warn_keys('maturity')
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            atlas.warn_keys('cell_type', 'sample')         # labels: no warning


def test_validate_platform_annotations(inputs, capsys):
    pd.DataFrame({'probe': ['p1'], 'gene': ['G0000']}).to_csv(inputs / 'ann.tsv', sep='\t', index=False)
    pd.DataFrame({'platform': ['ATH1'], 'annotation': ['ann.tsv']}).to_csv(inputs / 'pa.tsv', sep='\t', index=False)
    sheet = _sheet(platform='ATH1')
    assert _validate(inputs, sheet, ['--platform-annotations', inputs / 'pa.tsv']) == 0
    m = json.loads((inputs / 'manifest.json').read_text())
    assert m['bulks']['b1']['gene_map'] == str((inputs / 'ann.tsv').resolve())
    pd.DataFrame({'probe': ['p1']}).to_csv(inputs / 'ann.tsv', sep='\t', index=False)
    assert _validate(inputs, sheet, ['--platform-annotations', inputs / 'pa.tsv']) == 2
    assert "needs the columns ['probe', 'gene']" in capsys.readouterr().err


# --- build-reference, metacells, prepare-bulk, simulate: bad input -------------------------------------------------

def test_build_reference_bad_input(inputs, capsys):
    base = ['build-reference', '--atlas', inputs / 'atlas.h5ad', '--cell-type-key', 'cell_type', '--sample-key',
            'sample', '--out']
    assert run(*base, inputs / 'ref', '--layer', 'raw') == 2
    assert 'no layer' in capsys.readouterr().err
    (inputs / 'full').mkdir()
    (inputs / 'full' / 'x.txt').write_text('mine')
    assert run(*base, inputs / 'full') == 2
    assert 'must be a new or empty directory' in capsys.readouterr().err
    assert (inputs / 'full' / 'x.txt').read_text() == 'mine'


def test_metacells_never_writes_into_its_input(pipeline, tmp_path, capsys):
    shutil.copytree(pipeline / 'reference', tmp_path / 'reference')
    before = {p: p.stat().st_mtime_ns for p in (tmp_path / 'reference').rglob('*')}
    args = ['metacells', '--atlas', pipeline / 'atlas.h5ad', '--reference', tmp_path / 'reference',
            '--latent-key', 'X_latent', '--out']
    assert run(*args, tmp_path / 'reference') == 2
    assert 'new directory' in capsys.readouterr().err
    (tmp_path / 'staged').symlink_to(tmp_path / 'reference')        # a Nextflow-staged input
    assert run(*args, tmp_path / 'staged') == 2
    # a new directory inside the input, directly or through the staged link
    assert run(*args, tmp_path / 'reference' / 'mc') == 2
    assert run(*args, tmp_path / 'staged' / 'mc2') == 2
    assert 'outside the input' in capsys.readouterr().err
    assert before == {p: p.stat().st_mtime_ns for p in (tmp_path / 'reference').rglob('*')}
    # a staged (linked) input with --out elsewhere is how the pipeline runs it
    assert run('metacells', '--atlas', pipeline / 'atlas.h5ad', '--reference', tmp_path / 'staged',
               '--latent-key', 'X_latent', '--cells-per-metacell', 25, '--out', tmp_path / 'out' / 'reference_mc') == 0
    assert before == {p: p.stat().st_mtime_ns for p in (tmp_path / 'reference').rglob('*')}


def test_metacells_refuses_another_atlas(pipeline, tmp_path, capsys):
    pytest.importorskip('anndata')
    other = synthetic.atlas(n_genes=300, cells_per_type=90)
    other.write_h5ad(tmp_path / 'other.h5ad')
    assert run('metacells', '--atlas', tmp_path / 'other.h5ad', '--reference', pipeline / 'reference',
               '--latent-key', 'X_latent', '--out', tmp_path / 'mc') == 2
    assert 'differ from the reference' in capsys.readouterr().err


def test_prepare_bulk_gene_map_and_overlap(pipeline, tmp_path, capsys):
    (tmp_path / 'probes.csv').write_text('probe,s1,s2\np1,1,2\np2,3,4\np3,5,6\np4,7,8\n')
    (tmp_path / 'map.tsv').write_text('probe\tgene\np1\tG0001\np2\tG0001\np3\tG0002\np4\tNOT_IN_REF\n')
    args = ['prepare-bulk', '--counts', tmp_path / 'probes.csv', '--reference', pipeline / 'reference',
            '--gene-map', tmp_path / 'map.tsv', '--out', tmp_path / 'x.bulk.parquet', '--report',
            tmp_path / 'x.overlap.tsv']
    assert run(*args, '--min-overlap', 0) == 0
    b = pd.read_parquet(tmp_path / 'x.bulk.parquet').set_index('gene')
    assert b.loc['G0001'].tolist() == [4.0, 6.0] and b.loc['G0002'].tolist() == [5.0, 6.0]
    assert tsv(tmp_path / 'x.overlap.tsv').iloc[0].tolist() == ['x', 4, 3, 2, 2 / 300, 2]
    (tmp_path / 'x.bulk.parquet').unlink()
    assert run(*args, '--min-overlap', 0.5) == 2
    assert 'below --min-overlap' in capsys.readouterr().err
    assert not (tmp_path / 'x.bulk.parquet').exists() and (tmp_path / 'x.overlap.tsv').exists()


def _prepare(pipeline, tmp_path, table, out='x.bulk.parquet', report='x.overlap.tsv'):
    (tmp_path / 'counts.tsv').write_text(table)
    return run('prepare-bulk', '--counts', tmp_path / 'counts.tsv', '--reference', pipeline / 'reference',
               '--min-overlap', 0, '--out', tmp_path / out, '--report', tmp_path / report)


@pytest.mark.parametrize('table,message', [
    ('gene\ts1\ts2\nG0001\t-5\t3\nG0002\t1\t2\n', 'negative values'),
    ('gene\ts1\ts2\nG0001\t0\t3\nG0002\t0\t2\nNOT_IN_REF\t7\t1\n', "['s1'] are all zero over the genes it "
                                                                         "shares"),
    ('gene\ts1\nNOPE1\t1\nNOPE2\t2\n', 'no gene of the bulk is in the reference'),
])
def test_prepare_bulk_bad_values(pipeline, tmp_path, table, message, capsys):
    assert _prepare(pipeline, tmp_path, table) == 2
    assert message in capsys.readouterr().err
    assert not (tmp_path / 'x.bulk.parquet').exists()


def test_prepare_bulk_warns_about_log_values_and_creates_folders(pipeline, tmp_path):
    with pytest.warns(UserWarning, match='looks log-transformed'):
        assert _prepare(pipeline, tmp_path, 'gene\ts1\nG0001\t7.31\nG0002\t2.5\n', out='new/x.bulk.parquet',
                        report='other/x.overlap.tsv') == 0
    assert (tmp_path / 'new' / 'x.bulk.parquet').exists() and (tmp_path / 'other' / 'x.overlap.tsv').exists()
    assert tsv(tmp_path / 'other' / 'x.overlap.tsv')['bulk_id'].tolist() == ['x']


def test_prepare_bulk_takes_the_bulk_id_from_out(pipeline, tmp_path, capsys):
    assert _prepare(pipeline, tmp_path, 'gene\ts1\nG0001\t7\n', out='x.parquet') == 2
    assert 'must be named <bulk_id>.bulk.parquet' in capsys.readouterr().err


def test_simulate_cells_needs_cells(tmp_path, capsys):
    synthetic.reference(**SMALL, keep_cells=False).save(tmp_path / 'ref')
    assert run('simulate', '--reference', tmp_path / 'ref', '--kind', 'cells', '--out', tmp_path / 's') == 2
    assert 'needs a reference with cells' in capsys.readouterr().err
    assert run('simulate', '--reference', tmp_path / 'ref', '--kind', 'profiles', '--n', 3,
               '--out', tmp_path / 'p') == 0


# --- run: skipped, failed, bad input (no atlas needed) --------------------------------------------------------------

@pytest.fixture(scope='module')
def saved(tmp_path_factory):
    """A saved synthetic reference (with cells, no metacells) and a bulk of 4 samples and of 1 sample."""
    d = tmp_path_factory.mktemp('saved')
    ref = synthetic.reference(**SMALL)
    ref.save(d / 'reference')
    bulk, truth = synthetic.mixtures(ref, n=4, seed=1)
    Benchmark('b', bulk, 'truth', truth=truth).save(d / 'bench')
    bulk.iloc[:, :1].rename_axis('gene').reset_index().to_parquet(d / 'one.bulk.parquet', index=False)
    one = Reference(ref.by_sample.loc[ref.by_sample.index.get_level_values('cell_type') == 'Cortex'],
                    ref.n_cells.loc[ref.n_cells.index.get_level_values('cell_type') == 'Cortex'], min_cells=50)
    one.save(d / 'one_type')
    return d


def _run(saved, out, method, bulk='bench', reference='reference', *extra):
    return run('run', '--method', method, '--reference', saved / reference, '--bulk', saved / bulk,
               '--out', out / f'x.{method}', *extra)


@pytest.mark.parametrize('method,bulk,reference,why', [
    ('bisque', 'one.bulk.parquet', 'reference', 'at least 2 bulk samples'),
    ('metacells_l1', 'bench', 'reference', 'needs metacells'),
    ('nnls_markers', 'bench', 'one_type', 'at least 2 cell types'),
    ('dwls', 'bench', 'one_type', 'at least 2 cell types'),
])
def test_run_not_applicable_is_skipped(saved, tmp_path, method, bulk, reference, why):
    assert _run(saved, tmp_path, method, bulk, reference) == 0
    s = status(tmp_path / f'x.{method}.status.json')
    assert s['status'] == 'skipped' and s['exit_code'] == 3 and why in s['message'] and s['bulk_id'] == 'x'
    assert sorted(p.name for p in tmp_path.iterdir()) == [f'x.{method}.status.json']


def test_run_not_applicable_found_while_running_is_skipped(saved, tmp_path, monkeypatch):
    def not_applicable(self, ref, bulk):
        raise methods.NotApplicable('found out while running')
    monkeypatch.setattr(methods.DWLS, 'estimate', not_applicable)
    assert _run(saved, tmp_path, 'dwls') == 0
    s = status(tmp_path / 'x.dwls.status.json')
    assert s['status'] == 'skipped' and s['exit_code'] == 3 and s['message'] == 'found out while running'


def test_run_method_that_raises_is_failed(saved, tmp_path):
    p = json.dumps({'command': [str(tmp_path / 'no-such-Rscript')]})
    assert _run(saved, tmp_path, 'bayesprism', 'bench', 'reference', '--params', p) == 0
    s = status(tmp_path / 'x.bayesprism.status.json')
    assert s['status'] == 'failed' and s['exit_code'] == 4 and 'FileNotFoundError' in s['message']
    assert '\n' not in s['message'] and 'Traceback' in s['traceback']
    assert not (tmp_path / 'x.bayesprism.fractions.tsv').exists()


def test_run_params_file_inline_and_seed(saved, tmp_path):
    (tmp_path / 'p.json').write_text(json.dumps({'n_sub': 5}))
    assert _run(saved, tmp_path, 'dwls', 'bench', 'reference', '--params', tmp_path / 'p.json', '--seed', 3) == 0
    info = json.loads((tmp_path / 'x.dwls.info.json').read_text())
    assert info['params']['n_sub'] == 5 and info['params']['seed'] == 3
    assert _run(saved, tmp_path, 'nnls_markers', 'bench', 'reference', '--params', '{"genes": "expressed"}') == 0
    assert json.loads((tmp_path / 'x.nnls_markers.info.json').read_text())['params']['genes'] == 'expressed'


@pytest.mark.parametrize('extra,message', [
    (['--method', 'nope'], 'unknown method'),
    (['--method', 'dwls', '--params', '{"lam": 1}'], 'has no parameter'),
    (['--method', 'dwls', '--params', '[1]'], 'must be a JSON object'),
    (['--method', 'dwls', '--params', '{n_sub: 1}'], 'not valid JSON'),
    (['--method', 'dwls', '--params', 'missing.json'], 'params file not found'),
    (['--method', 'dwls', '--params', '{"seed": 1}', '--seed', '2'], 'differ'),
])
def test_run_bad_input(saved, tmp_path, extra, message, capsys):
    assert run('run', '--reference', saved / 'reference', '--bulk', saved / 'bench', '--out',
               tmp_path / f'x.{extra[1]}', *extra) == 2
    assert message in capsys.readouterr().err
    assert not list(tmp_path.glob('*.status.json'))


def test_run_out_must_be_bulk_id_dot_method(saved, tmp_path, capsys):
    for out in ['x_dwls', 'x.nnls_markers']:
        assert run('run', '--method', 'dwls', '--reference', saved / 'reference', '--bulk', saved / 'bench',
                   '--out', tmp_path / out) == 2
        assert 'must be <bulk_id>.dwls' in capsys.readouterr().err
    assert not list(tmp_path.iterdir())


def test_run_invalid_estimate_is_failed(saved, tmp_path, monkeypatch):
    def nan_estimate(self, ref, bulk):
        est = pd.DataFrame(1.0 / len(ref.cell_types), index=ref.cell_types, columns=bulk.columns)
        est.iloc[0, 1] = np.nan
        return est
    monkeypatch.setattr(methods.NNLS, 'estimate', nan_estimate)
    assert _run(saved, tmp_path, 'nnls_markers') == 0
    s = status(tmp_path / 'x.nnls_markers.status.json')
    assert s['status'] == 'failed' and s['exit_code'] == 4 and 'not finite numbers' in s['message']
    assert sorted(p.name for p in tmp_path.iterdir()) == ['x.nnls_markers.status.json']


def test_run_bulk_without_shared_genes_is_bad_input(saved, tmp_path, capsys):
    pd.DataFrame({'gene': ['nope1', 'nope2'], 's': [1.0, 2.0]}).to_parquet(tmp_path / 'z.bulk.parquet', index=False)
    assert run('run', '--method', 'nnls_markers', '--reference', saved / 'reference', '--bulk',
               tmp_path / 'z.bulk.parquet', '--out', tmp_path / 'z.nnls_markers') == 2
    assert 'shares no genes' in capsys.readouterr().err


# --- evaluate and merge: failure paths ------------------------------------------------------------------------------

def test_evaluate_records_metric_failures_and_exits_0(saved, tmp_path):
    # an `order` benchmark on a reference whose groups have no 'meristem': every method's metrics fail
    ref = Reference.load(saved / 'reference')
    bulk = synthetic.mixtures(ref, n=3)[0]
    Benchmark('o', bulk, 'order', order={'s': list(bulk.columns)}).save(tmp_path / 'o')
    for m in ['nnls_markers', 'nnls_expressed']:
        assert run('run', '--method', m, '--reference', saved / 'reference', '--bulk', tmp_path / 'o',
                   '--out', tmp_path / f'o.{m}') == 0
    assert run('evaluate', '--benchmark', tmp_path / 'o', '--reference', saved / 'reference', '--fractions',
               *tmp_path.glob('o.*.fractions.tsv'), '--out', tmp_path / 'o.metrics.tsv') == 0
    s = status(tmp_path / 'o.evaluate_status.json')
    assert s['scored'] == [] and [f['method'] for f in s['failed']] == ['nnls_expressed', 'nnls_markers']
    assert "meristem" in s['failed'][0]['message']
    assert tsv(tmp_path / 'o.metrics.tsv').empty
    assert run('merge', '--metrics', tmp_path / 'o.metrics.tsv', '--evaluate-status',
               tmp_path / 'o.evaluate_status.json', '--out', tmp_path / 'metrics.tsv', '--summary',
               tmp_path / 'summary.tsv', '--status-out', tmp_path / 'evaluate_status.tsv') == 0
    assert tsv(tmp_path / 'evaluate_status.tsv')[['benchmark', 'method']].values.tolist() == \
        [['o', 'nnls_expressed'], ['o', 'nnls_markers']]


def test_evaluate_ground_truth_typo_stops(saved, tmp_path, capsys):
    assert run('run', '--method', 'nnls_markers', '--reference', saved / 'reference', '--bulk', saved / 'bench',
               '--out', tmp_path / 'b.nnls_markers') == 0
    pd.read_parquet(saved / 'bench' / 'bulk.parquet').to_parquet(tmp_path / 'b.bulk.parquet', index=False)
    t = pd.read_csv(saved / 'bench' / 'truth.tsv', sep='\t')
    t['cell_type'] = t['cell_type'].replace({'Endodermis': 'Endoderm'})
    t.to_csv(tmp_path / 't.tsv', sep='\t', index=False)
    assert run('evaluate', '--benchmark', tmp_path / 'b.bulk.parquet', '--truth', tmp_path / 't.tsv', '--kind',
               'truth', '--reference', saved / 'reference', '--fractions', tmp_path / 'b.nnls_markers.fractions.tsv',
               '--out', tmp_path / 'b.metrics.tsv') == 2
    assert "did you mean 'Endodermis'" in capsys.readouterr().err
    assert not (tmp_path / 'b.metrics.tsv').exists()


def test_evaluate_refuses_files_of_another_bulk(saved, tmp_path, capsys):
    assert run('run', '--method', 'nnls_markers', '--reference', saved / 'reference', '--bulk', saved / 'bench',
               '--out', tmp_path / 'other.nnls_markers') == 0
    assert run('evaluate', '--benchmark', saved / 'bench', '--reference', saved / 'reference', '--fractions',
               tmp_path / 'other.nnls_markers.fractions.tsv', '--out', tmp_path / 'b.metrics.tsv') == 2
    assert "of bulk 'other', not of the benchmark 'b'" in capsys.readouterr().err


def test_evaluate_unreadable_fractions_is_a_metric_failure(saved, tmp_path):
    assert run('run', '--method', 'nnls_markers', '--reference', saved / 'reference', '--bulk', saved / 'bench',
               '--out', tmp_path / 'b.nnls_markers') == 0
    fr = tsv(tmp_path / 'b.nnls_markers.fractions.tsv')
    fr.iloc[0, 1] = np.nan
    fr.to_csv(tmp_path / 'b.dwls.fractions.tsv', sep='\t', index=False, na_rep='NA')
    assert run('evaluate', '--benchmark', saved / 'bench', '--reference', saved / 'reference', '--fractions',
               tmp_path / 'b.nnls_markers.fractions.tsv', tmp_path / 'b.dwls.fractions.tsv',
               '--out', tmp_path / 'b.metrics.tsv') == 0
    s = status(tmp_path / 'b.evaluate_status.json')
    assert s['scored'] == ['nnls_markers'] and [f['method'] for f in s['failed']] == ['dwls']
    assert 'not numbers' in s['failed'][0]['message']


def test_merge_metrics_records_planned_benchmarks_not_evaluated(tmp_path, capsys):
    cols = 'benchmark\tkind\tmethod\tsample\tmetric\tvalue\n'
    (tmp_path / 'a.metrics.tsv').write_text(cols + 'a\ttruth\tnnls_markers\ts1\trmse\t0.1\n')
    (tmp_path / 'a.evaluate_status.json').write_text(json.dumps({'benchmark': 'a', 'kind': 'truth',
                                                                 'scored': ['nnls_markers'], 'failed': []}))
    (tmp_path / 'planned.json').write_text(json.dumps(['a', {'benchmark': 'gone'}]))
    assert run('merge', '--metrics', tmp_path / 'a.metrics.tsv', '--evaluate-status',
               tmp_path / 'a.evaluate_status.json', '--planned', tmp_path / 'planned.json', '--out',
               tmp_path / 'metrics.tsv', '--summary', tmp_path / 'summary.tsv', '--status-out',
               tmp_path / 'evaluate_status.tsv') == 0
    es = pd.read_csv(tmp_path / 'evaluate_status.tsv', sep='\t', keep_default_na=False)
    assert es.values.tolist() == [['gone', '', NOT_EVALUATED]]
    assert '1 planned benchmark(s) were not evaluated' in capsys.readouterr().err


def test_merge_records_killed_and_skipped_pairs(saved, tmp_path, capsys):
    assert run('run', '--method', 'nnls_markers', '--reference', saved / 'reference', '--bulk', saved / 'bench',
               '--out', tmp_path / 'b.nnls_markers') == 0
    assert run('run', '--method', 'bisque', '--reference', saved / 'reference', '--bulk', saved / 'one.bulk.parquet',
               '--out', tmp_path / 'one.bisque') == 0
    (tmp_path / 'planned.json').write_text(json.dumps([{'bulk_id': 'b', 'method': 'nnls_markers'},
                                                       {'bulk_id': 'one', 'method': 'bisque'},
                                                       {'bulk_id': 'b', 'method': 'dwls'}]))
    (tmp_path / 'skipped.json').write_text(json.dumps([{'bulk_id': 'b', 'method': 'metacells_l1',
                                                        'reason': 'needs metacells'}]))
    args = ['merge', '--fractions', tmp_path / 'b.nnls_markers.fractions.tsv', '--status',
            *tmp_path.glob('*.status.json'), '--planned', tmp_path / 'planned.json', '--skipped',
            tmp_path / 'skipped.json', '--out', tmp_path / 'fractions.tsv', '--status-out', tmp_path / 'st.tsv']
    assert run(*args) == 0
    st = tsv(tmp_path / 'st.tsv')
    assert st.values.tolist() == [
        ['b', 'dwls', 'failed', KILLED],
        ['b', 'metacells_l1', 'skipped', 'needs metacells'],
        ['b', 'nnls_markers', 'ok', np.nan],
        ['one', 'bisque', 'skipped', st.iloc[3]['reason']]]
    assert 'at least 2 bulk samples' in st.iloc[3]['reason']
    assert '2 pair(s) skipped and 1 failed' in capsys.readouterr().err
    fr = tsv(tmp_path / 'fractions.tsv')
    assert set(fr['method']) == {'nnls_markers'} and len(fr) == 4 * 12
    # a status ok without its fractions file is an inconsistent input
    assert run(*[a for a in args if a != tmp_path / 'b.nnls_markers.fractions.tsv']) == 2
    capsys.readouterr()
    # a pair that was not planned is included, with a warning
    (tmp_path / 'planned.json').write_text(json.dumps([{'bulk_id': 'b', 'method': 'nnls_markers'}]))
    assert run(*args) == 0
    assert "not in --planned are included" in capsys.readouterr().err
    assert len(tsv(tmp_path / 'st.tsv')) == 3


def test_merge_keys_status_files_by_name(saved, tmp_path, capsys):
    assert run('run', '--method', 'nnls_markers', '--reference', saved / 'reference', '--bulk', saved / 'bench',
               '--out', tmp_path / 'b.nnls_markers') == 0
    shutil.copy(tmp_path / 'b.nnls_markers.status.json', tmp_path / 'c.nnls_markers.status.json')
    assert run('merge', '--status', tmp_path / 'c.nnls_markers.status.json', '--out', tmp_path / 'f.tsv',
               '--status-out', tmp_path / 's.tsv') == 2
    assert "named for ('c', 'nnls_markers') but holds the status of ('b', 'nnls_markers')" in \
        capsys.readouterr().err


def test_merge_needs_one_mode(tmp_path, capsys):
    assert run('merge', '--out', tmp_path / 'x', '--status-out', tmp_path / 'y') == 2
    assert 'either' in capsys.readouterr().err


# --- the command itself -------------------------------------------------------------------------------------------

def test_help_documents_every_subcommand(capsys):
    with pytest.raises(SystemExit) as e:
        main(['--help'])
    assert e.value.code == 0
    out = capsys.readouterr().out
    for c in ['methods', 'validate', 'build-reference', 'metacells', 'prepare-bulk', 'simulate', 'run', 'evaluate',
              'merge', 'plot', 'exit codes']:
        assert c in out
    with pytest.raises(SystemExit) as e:
        main(['--version'])
    # the installed package takes its version from __init__.py (pyproject.toml, tool.hatch.version)
    assert e.value.code == 0 and capsys.readouterr().out == f"deconv {version('deconv')}\n"


def test_unreadable_file_is_bad_input(saved, tmp_path, capsys):
    import os
    if os.geteuid() == 0:
        pytest.skip('root reads any file')
    (tmp_path / 'c.tsv').write_text('gene\ts\nG0001\t1\n')
    (tmp_path / 'c.tsv').chmod(0)
    assert run('prepare-bulk', '--counts', tmp_path / 'c.tsv', '--reference', saved / 'reference', '--out',
               tmp_path / 'c.bulk.parquet', '--report', tmp_path / 'c.overlap.tsv') == 2
    err = capsys.readouterr().err
    assert 'Permission denied' in err and 'c.tsv' in err and 'Traceback' not in err


def test_unexpected_error_exits_1_with_a_traceback(monkeypatch, capsys):
    def boom():
        raise KeyError('a bug')
    monkeypatch.setattr(methods, 'describe', boom)
    assert main(['methods', '--json']) == 1
    err = capsys.readouterr().err
    assert 'unexpected error, please report it: KeyError' in err and 'Traceback' in err


def test_unknown_argument_is_bad_input(capsys):
    with pytest.raises(SystemExit) as e:
        main(['run', '--nope'])
    assert e.value.code == 2


def test_startup_does_not_import_optional_dependencies():
    code = ("import sys, io; from deconv.cli import main; main(['methods']); "
            "bad = [m for m in ('anndata', 'h5py', 'matplotlib', 'sklearn') if m in sys.modules]; "
            "print(bad); sys.exit(1 if bad else 0)")
    r = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr


def test_installed_entry_point(saved, tmp_path):
    exe = shutil.which('deconv', path=str(Path(sys.executable).parent))
    if exe is None:
        pytest.skip('the deconv entry point is not installed in this environment')
    r = subprocess.run([exe, 'run', '--method', 'nnls_markers', '--reference', str(saved / 'reference'), '--bulk',
                        str(saved / 'bench'), '--out', str(tmp_path / 'b.nnls_markers')], capture_output=True,
                       text=True)
    assert r.returncode == 0, r.stderr
    assert status(tmp_path / 'b.nnls_markers.status.json')['status'] == 'ok'
    r = subprocess.run([exe, 'run', '--method', 'nope', '--reference', str(saved / 'reference'), '--bulk',
                        str(saved / 'bench'), '--out', str(tmp_path / 'b.nope')], capture_output=True, text=True)
    assert r.returncode == 2 and 'unknown method' in r.stderr
