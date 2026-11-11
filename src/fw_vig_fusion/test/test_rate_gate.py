import numpy as np
import pytest

from fw_vig_fusion.rate_gate import StampRateGate


@pytest.mark.parametrize('rate',[0.,16.,20.,100.])
def test_native_or_higher_rate_is_identity_even_with_jitter_duplicates_and_restarts(rate):
    gate=StampRateGate(rate,16.)
    epochs=[1626088394419980300+i*62500000+(i%5-2)*1000000 for i in range(320)]
    epochs.insert(2,epochs[1]);epochs+=epochs[:20]
    assert [t for t in epochs if gate.accept(t)]==epochs


@pytest.mark.parametrize('rate',[1.,5.,10.,12.5])
def test_decimation_has_target_average_without_mutating_or_synthesizing_epochs(rate):
    gate=StampRateGate(rate,16.)
    epochs=[1626088394419980300+i*62500000 for i in range(1600)]
    selected=[t for t in epochs if gate.accept(t)]
    assert len(selected)==round(100*rate)
    assert all(t in epochs for t in selected)
    assert len(set(selected))==len(selected)
    assert max(np.diff(selected))*1e-9<=1/rate+.0625


def test_gaps_do_not_cause_catchup_or_repeats_and_rewinds_start_fresh():
    gate=StampRateGate(10.,16.)
    assert gate.accept(1000000000)
    assert not gate.accept(1000000000)
    assert not gate.accept(1050000000)
    assert gate.accept(9000000000)
    assert not gate.accept(9000000001)
    assert gate.accept(500000000) # New bag epoch, unchanged timestamp.
    assert not gate.accept(550000000)
    gate.reset();assert gate.accept(550000000)


@pytest.mark.parametrize('rate',[-1.,float('nan'),float('inf')])
def test_invalid_rates_fail(rate):
    with pytest.raises(ValueError):StampRateGate(rate,16.)
    with pytest.raises(ValueError):StampRateGate(10.,rate)
