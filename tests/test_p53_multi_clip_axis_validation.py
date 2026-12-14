import numpy as np
from research.p53_multi_clip_axis_validation import center_xy, distance, mean_stats

def test_bbox_center_converts_yxyx_to_xy():
    assert np.allclose(center_xy([0.2,0.1,0.6,0.5]),[0.3,0.4])

def test_distance_confirms_axis_correction():
    native=[0.65,0.18]; projected_yx=[0.18,0.65]
    assert distance(projected_yx[::-1],native)<1e-12
    assert distance(projected_yx,native)>0.6

def test_stats_ignore_missing_values():
    result=mean_stats([0.1,None,0.3])
    assert result["count"]==2
    assert abs(result["mean"]-0.2)<1e-12
