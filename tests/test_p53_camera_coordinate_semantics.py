import numpy as np
import pytest
from research.p53_camera_coordinate_semantics import kubric_intrinsics,camera_to_world_matrix,project_via_homogeneous,project_candidate_formula

def test_kubric_intrinsics_signs_and_aspect_ratio():
 k=kubric_intrinsics(35,32,128,128)
 assert k[0,0]==pytest.approx(35/32); assert k[1,1]==pytest.approx(-35/32); assert k[2,2]==-1

def test_camera_to_world_identity_and_translation():
 t=camera_to_world_matrix([1,2,3],[1,0,0,0])
 assert np.allclose(t[:3,:3],np.eye(3)); assert np.allclose(t[:3,3],[1,2,3])

def test_homogeneous_projection_matches_candidate_formula():
 p=np.array([[.2,.1,-2.],[-.3,.2,-3.]])
 pos=np.array([0.,0.,0.]); q=np.array([1.,0.,0.,0.]); T=camera_to_world_matrix(pos,q); K=kubric_intrinsics(35,32,128,128)
 a,va,_=project_via_homogeneous(p,T,K); b,vb=project_candidate_formula(p,pos,q,35,32,128,128)
 assert va.all() and vb.all(); assert np.allclose(a,b,atol=1e-12)

def test_inverse_transform_round_trip():
 t=camera_to_world_matrix([1,2,3],[.9238795325,0,.3826834324,0])
 assert np.allclose(np.linalg.inv(t)@t,np.eye(4),atol=1e-12)
