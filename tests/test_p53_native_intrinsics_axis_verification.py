import numpy as np
import pytest
from research.p53_camera_coordinate_semantics import camera_to_world_matrix, kubric_intrinsics
from research.p53_native_intrinsics_axis_verification import project_uv

def test_official_kubric_intrinsics_exact_signs():
    k=kubric_intrinsics(35,32,128,128)
    assert k[0,0]==pytest.approx(35/32)
    assert k[1,1]==pytest.approx(-35/32)
    assert k[0,2]==pytest.approx(-0.5)
    assert k[1,2]==pytest.approx(-0.5)
    assert k[2,2]==pytest.approx(-1.0)

def test_positive_camera_x_moves_image_x_right_and_y_up():
    t=camera_to_world_matrix([0,0,0],[1,0,0,0])
    k=kubric_intrinsics(35,32,128,128)
    points=np.array([[0,0,-2],[0.1,0,-2],[0,0.1,-2]],dtype=float)
    uv,valid=project_uv(points,t,k)
    assert valid.all()
    assert uv[1,0]>uv[0,0]
    assert uv[2,1]<uv[0,1]

def test_horizontal_flip_is_a_distinct_candidate():
    t=camera_to_world_matrix([0,0,0],[1,0,0,0])
    k=kubric_intrinsics(35,32,128,128)
    flipped=k.copy(); flipped[0,0]*=-1
    p=np.array([[0.2,0,-2]],dtype=float)
    uv,_=project_uv(p,t,k); uv_flip,_=project_uv(p,t,flipped)
    assert uv[0,0]>.5 and uv_flip[0,0]<.5
