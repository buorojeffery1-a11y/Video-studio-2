import numpy as np
from research.p53_geometry_annotation_audit import summarize_value

def test_nested_pose_arrays_keep_shapes():
    value={"position":np.array([[1,2,3],[4,5,6]],dtype=np.float32),"rotation":np.array([0,0,0,1],dtype=np.float32)}
    r=summarize_value(value,"instances")
    assert r["fields"]["position"]["shape"]==[2,3]
    assert r["fields"]["rotation"]["values_preview"]==[0.0,0.0,0.0,1.0]

def test_large_arrays_are_summarized():
    r=summarize_value(np.arange(100,dtype=np.float32))
    assert r["shape"]==[100] and r["min"]==0.0 and r["max"]==99.0
    assert "values_preview" not in r

def test_nonfinite_values_are_counted():
    r=summarize_value(np.array([1.0,np.nan,np.inf],dtype=np.float32))
    assert r["finite_fraction"]==1/3 and r["min"]==1.0

def test_recursion_depth_is_bounded():
    r=summarize_value({"nested":{"deeper":np.ones(1)}},max_depth=1)
    assert r["fields"]["nested"]["kind"]=="depth_limit"
