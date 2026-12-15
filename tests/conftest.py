import pytest


@pytest.fixture(autouse=True)
def _no_usetex():
    """Importing plot_statistics turns text.usetex on for the whole process, after
    which any ChannelFlow built by a later test dies in plot_grid without TeX."""
    try:
        import matplotlib
    except ImportError:
        yield
        return
    with matplotlib.rc_context({"text.usetex": False}):
        yield
