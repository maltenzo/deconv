import matplotlib
import pytest

matplotlib.use('Agg')

from deconv import methods, synthetic  # noqa: E402
from deconv import plotting  # noqa: E402


def test_synthetic_recovered_by_nnls():
    ref = synthetic.reference(cells_per_type=120)
    bulk, truth = synthetic.mixtures(ref, n=3)
    est = methods.NNLS().estimate(ref, bulk)
    assert (est - truth).abs().max().max() < 1e-6


def test_section_identity_and_values():
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots()
    assert plotting.root_section(None, ax, legend=True) is None
    sm = plotting.root_section({'Cortex': 1.0, 'Endodermis': 0.2}, ax, absent=['Endodermis'], colorbar=False)
    assert sm is not None
    plt.close(fig)


def test_unknown_label_warns():
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots()
    with pytest.warns(UserWarning, match='no region'):
        plotting.root_section({'Cortex': 1.0, 'Rare': 0.5}, ax, colorbar=False)
    plt.close(fig)


def test_from_estimate():
    import matplotlib.pyplot as plt
    ref = synthetic.reference(cells_per_type=120)
    bulk, _ = synthetic.mixtures(ref, n=3)
    fig = plotting.from_estimate(methods.NNLS().estimate(ref, bulk))
    assert len(fig.axes) == 4  # 3 sections + colour bar
    plt.close(fig)
