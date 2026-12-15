import numpy as np
import pytest
from research.p53_camera_geometry_sensitivity import (
    axis_angle_quaternion, quaternion_multiply, box_diagonal, perturbations, summarize,
)

def test_axis_angle_quaternion_is_unit_and_axis_specific():
    q=axis_angle_quaternion(2,np.pi/2)
    assert np.linalg.norm(q)==pytest.approx(1.0)
    assert q[3]==pytest.approx(np.sin(np.pi/4))

def test_quaternion_multiply_identity():
    q=np.array([1.,0.,0.,0.]); r=axis_angle_quaternion(0,0.2)
    assert quaternion_multiply(q,r)==pytest.approx(r)

def test_perturbations_are_symmetric_and_separated_by_family():
    corners=np.array([[0,0,0],[1,1,1],[0,1,0],[1,0,1],[0,0,1],[1,1,0],[0,1,1],[1,0,0]],dtype=float)
    pos=np.zeros(3); quat=np.array([1.,0.,0.,0.])
    p=perturbations(corners,pos,quat,35.,32.)
    assert len(p)==22
    assert p['camera_position_x_plus'][1][0]==pytest.approx(0.01*np.sqrt(3))
    assert p['camera_position_x_minus'][1][0]==pytest.approx(-0.01*np.sqrt(3))
    assert p['geometry_scale_plus_1pct'][4].mean(axis=0)==pytest.approx(corners.mean(axis=0))
    assert p['geometry_scale_minus_1pct'][4].mean(axis=0)==pytest.approx(corners.mean(axis=0))
    assert p['focal_plus_1pct'][3]==pytest.approx(35.35)
    assert p['focal_minus_1pct'][3]==pytest.approx(34.65)

def test_summarize_empty_and_nonempty():
    assert summarize([])['count']==0
    assert summarize([1.,2.,3.])['mean']==pytest.approx(2.)
