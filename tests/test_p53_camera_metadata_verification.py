import numpy as np
import pytest
from research.p53_camera_metadata_verification import quat_matrix, quaternion_diagnostics, camera_frame_audit

def test_identity_quaternion_produces_proper_rotation():
    r=quat_matrix([1,0,0,0])
    assert np.allclose(r,np.eye(3))
    assert np.linalg.det(r)==pytest.approx(1.0)

def test_quaternion_sign_flip_is_same_rotation_for_continuity():
    d=quaternion_diagnostics([[1,0,0,0],[-1,0,0,0]])
    assert d['adjacent_rotation_step_max_degrees']==pytest.approx(0.0)
    assert d['all_rotation_matrices_proper_orthonormal']

def test_invalid_zero_quaternion_is_reported_not_normalized():
    d=quaternion_diagnostics([[0,0,0,0]])
    assert d['zero_norm_frames']==1
    assert not d['all_frames_finite_and_nonzero']

def test_camera_arrays_must_align_to_video_frames():
    camera={'positions':np.zeros((3,3)),'quaternions':np.tile([1.,0,0,0],(2,1)),
      'focal_length':35.,'sensor_width':32.}
    d=camera_frame_audit(camera,3)
    assert d['status']=='FAIL'
    assert not d['checks']['camera_quaternion_frames_match_video']

def test_valid_camera_metadata_passes_integrity_checks():
    camera={'positions':np.zeros((2,3)),'quaternions':np.tile([1.,0,0,0],(2,1)),
      'focal_length':35.,'sensor_width':32.}
    d=camera_frame_audit(camera,2)
    assert d['status']=='PASS'
    assert d['camera_arrays_frame_aligned']
