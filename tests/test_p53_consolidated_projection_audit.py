import importlib.util
from pathlib import Path
PATH=Path('research/p53_consolidated_projection_audit.py')
spec=importlib.util.spec_from_file_location('p53_final_audit',PATH)
mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
def test_all_agreed_evidence_phases_are_present_in_order():
    assert [x['phase'] for x in mod.EVIDENCE]==['5.3.25','5.3.26','5.3.27','5.3.28','5.3.29','5.3.30','5.3.31']
    assert all(x['status']=='passed' for x in mod.EVIDENCE)
def test_final_decisions_do_not_apply_unvalidated_corrections():
    text=' '.join(x['decision'] for x in mod.DECISIONS)
    assert 'Do not apply a global focal multiplier' in text
    assert 'do not change values based on sensitivity alone' in text
    assert 'No geometry scaling or translation correction' in text
def test_scope_boundary_is_explicit_in_source():
    source=PATH.read_text()
    assert 'Phase 5.3.32 is the agreed endpoint' in source
    assert 'Phase 5.3.33' in source
