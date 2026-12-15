import numpy as np
import pytest
from research.p53_camera_geometry_cross_dataset import bootstrap_mean_ci

def test_bootstrap_is_reproducible_and_clip_count_is_preserved():
    a=bootstrap_mean_ci([1.,2.,3.,4.],np.random.default_rng(17),iterations=500)
    b=bootstrap_mean_ci([1.,2.,3.,4.],np.random.default_rng(17),iterations=500)
    assert a==b
    assert a['clips']==4
    assert a['mean']==pytest.approx(2.5)
    assert a['ci95_low']<=a['mean']<=a['ci95_high']

def test_single_clip_has_no_bootstrap_interval():
    result=bootstrap_mean_ci([0.5],np.random.default_rng(1))
    assert result=={'mean':0.5,'ci95_low':None,'ci95_high':None,'clips':1}

def test_empty_clip_set_is_explicit():
    result=bootstrap_mean_ci([],np.random.default_rng(1))
    assert result['clips']==0 and result['mean'] is None
