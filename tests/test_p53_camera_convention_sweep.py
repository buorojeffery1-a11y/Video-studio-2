import numpy as np
from research.p53_camera_convention_sweep import quat_matrix, project_box

def test_identity_quaternion_matrix():
    np.testing.assert_allclose(quat_matrix([1,0,0,0],"wxyz"),np.eye(3),atol=1e-12)

def test_xyzw_identity_quaternion_matrix():
    np.testing.assert_allclose(quat_matrix([0,0,0,1],"xyzw"),np.eye(3),atol=1e-12)

def test_projection_rejects_behind_camera():
    pts=np.array([[0,0,2],[1,1,2]],dtype=float)
    assert project_box(pts,[0,0,0],[1,0,0,0],35,32,128,128,"wxyz",False,-1,-1,-1) is None

def test_projection_returns_normalized_box():
    pts=np.array([[-1,-1,-5],[1,1,-5]],dtype=float)
    out=project_box(pts,[0,0,0],[1,0,0,0],35,32,128,128,"wxyz",False,-1,-1,-1)
    assert out.shape==(4,)
    assert np.all(out>=0) and np.all(out<=1)
    assert out[0]<out[2] and out[1]<out[3]
