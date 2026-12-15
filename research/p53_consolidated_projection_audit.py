"""Phase 5.3.32: consolidated projection audit and final decision.

This is an evidence synthesis of completed diagnostic phases 5.3.25–5.3.31.
It intentionally does not rerun or alter the projection implementation.
"""
from __future__ import annotations
import argparse, json
from pathlib import Path

EVIDENCE = [
 {'phase':'5.3.25','status':'passed','scope':'16 validation clips; 3,033 matched object-frame pairs across MOVi-C/E','findings':{'clipped_box_mae_movi_c':0.0236788907,'clipped_box_mae_movi_e':0.0236767735,'center_mae_movi_c':0.0123,'center_mae_movi_e':0.0121,'size_mae_movi_c':0.04735,'size_mae_movi_e':0.04734,'size_to_center_error_ratio_approx':3.8,'same_index_geometry_mapping':'strongly supported'},'limitations':['Synthetic Kubric validation only.','Does not establish real-world projection accuracy.']},
 {'phase':'5.3.26','status':'passed','scope':'16 validation clips; 3,033 matched object-frame pairs','findings':{'raw_height_width_mae_movi_c':[0.0827,0.1010],'raw_height_width_mae_movi_e':[0.0813,0.1044],'clipped_height_width_mae_movi_c':[0.0473,0.0474],'clipped_height_width_mae_movi_e':[0.0482,0.0465],'projected_boundaries_outside_image_fraction_movi_c':0.438,'projected_boundaries_outside_image_fraction_movi_e':0.423},'limitations':['Clipping reduces error but does not explain all residuals.']},
 {'phase':'5.3.27','status':'passed','scope':'16 validation clips; 17 focal multipliers tested','findings':{'baseline_clipped_box_mae':0.02368,'best_tested_global_focal_multiplier':0.975,'box_mae_at_0_975':0.02320,'center_mae_baseline':0.01219,'center_mae_at_0_975':0.01405,'outside_image_fraction_baseline':0.4276,'outside_image_fraction_at_0_975':0.4003,'box_error_improved_clips_at_0_975':'14/16','center_error_improved_clips_at_0_975':'0/16','height_error_improved_clips_at_0_975':'16/16'},'decision':'Do not apply a global focal multiplier; box gains are not accompanied by center gains.'},
 {'phase':'5.3.28','status':'passed','scope':'16 validation clips; 3,033 matched pairs','findings':{'movi_c_high_vs_low_boundary_exposure_clipped_box_mae':[0.02634,0.02102],'movi_e_high_vs_low_boundary_exposure_clipped_box_mae':[0.02402,0.02335]},'limitations':['Only eight clips per dataset; descriptive, not causal or inferential.']},
 {'phase':'5.3.29','status':'passed','scope':'16 validation clips; 3,033 matched pairs','findings':{'boundary_exposed_pairs':1297,'fully_inside_pairs':1736,'boundary_exposed_improved_after_clipping':1297,'boundary_exposed_worsened_after_clipping':0,'movi_c_severe_mae_before_after':[0.1051,0.0313],'movi_e_severe_mae_before_after':[0.1124,0.0337]},'decision':'Retain clipping as a supported boundary-handling step; do not infer upstream camera or geometry cause.'},
 {'phase':'5.3.30','status':'passed','scope':'16 validation clips; 3,033 matched object-frame pairs; 22 controlled perturbations per pair','findings':{'movi_c_mean_absolute_mae_change':{'camera_pose':0.0017639885,'camera_intrinsic':0.0008691432,'object_geometry':0.0007285372},'movi_e_mean_absolute_mae_change':{'camera_pose':0.0017123990,'camera_intrinsic':0.0008114917,'object_geometry':0.0005914919}},'limitations':['Sensitivity is not causal attribution.','Perturbation magnitudes are diagnostic, not estimates of actual parameter error.']},
 {'phase':'5.3.31','status':'passed','scope':'16 clips (8 per dataset); 3,033 matched pairs; clip-level bootstrap with 10,000 draws','findings':{'largest_sensitivity_camera_pose_clips':'16/16','pooled_clip_mean_sensitivity':{'camera_pose':0.0017360090,'camera_intrinsic':0.0008538550,'object_geometry':0.0006725900},'pooled_95_percentile_bootstrap_intervals':{'camera_pose':[0.0016298084,0.0018499643],'camera_intrinsic':[0.0007735866,0.0009415219],'object_geometry':[0.0006008010,0.0007444900]}},'limitations':['Only eight clips per dataset; bootstrap intervals are descriptive.','Repeated sensitivity ranking does not identify actual parameter faults.']}
]

DECISIONS = [
 {'area':'Projection convention','decision':'Keep the validated candidate convention unchanged.','basis':'Phase 5.3.14 and subsequent corrected-axis validation; quaternion wxyz, no rotation transpose, forward -Z, screen X +1, screen Y -1.'},
 {'area':'Object-to-geometry row mapping','decision':'Keep same-index mapping; do not add row remapping.','basis':'Phase 5.3.25 supported same-index geometry mapping.'},
 {'area':'Image-boundary handling','decision':'Keep clipping as boundary handling.','basis':'Phase 5.3.29: all 1,297 boundary-exposed pairs improved; fully-inside pairs were unchanged.'},
 {'area':'Global focal adjustment','decision':'Do not apply a global focal multiplier.','basis':'Phase 5.3.27 showed trade-offs: box error improved in 14/16 clips at 0.975, but center error improved in 0/16.'},
 {'area':'Camera-pose investigation','decision':'Prioritize camera-pose metadata/coordinate-convention verification in a future separately approved investigation; do not change values based on sensitivity alone.','basis':'Largest controlled sensitivity in all 16 clips across MOVi-C/E.'},
 {'area':'Object geometry','decision':'No geometry scaling or translation correction is justified by this audit.','basis':'Lower sensitivity than camera pose in the controlled tests; no measured actual geometry fault.'},
 {'area':'Model/training','decision':'No model or training changes.','basis':'These phases are projection diagnostics and evidence synthesis only.'}
]

def main():
 p=argparse.ArgumentParser(description=__doc__); p.add_argument('--output',type=Path,required=True); a=p.parse_args()
 result={'phase':'5.3.32','title':'Consolidated projection audit and final decision','status':'completed_evidence_synthesis',
  'evidence':EVIDENCE,'decisions':DECISIONS,
  'overall_conclusion':'The candidate projection convention and clipping behavior are supported by the available synthetic validation audits. A global focal adjustment is not justified. Controlled perturbations consistently show greater sensitivity to camera pose than to intrinsics or object geometry, but this is not evidence that the actual camera metadata is wrong. No additional projection-code change is justified by the current evidence.',
  'known_limitations':['All evaluated datasets are synthetic Kubric MOVi validation data, not real-world footage.','Only eight clips per dataset were used for several clip-level comparisons.','Object-frame pairs within clips are not independent statistical samples.','Sensitivity perturbations do not estimate the true error in camera or object parameters.','Earlier center-axis ordering errors in Phase 5.3.21 mean its center rankings are excluded; corrected axis-order work from 5.3.22 onward is used.','P4-C5 depth and P4-B mask-channel limitations are separate model/data architecture issues, not resolved by this projection audit.'],
  'explicit_non_actions':{'training_performed':False,'model_loaded_or_created':False,'optimizer_created':False,'checkpoint_written':False,'test_split_accessed':False,'shared_projection_modified':False,'focal_multiplier_applied':False,'geometry_correction_applied':False},
  'final_scope_boundary':'Phase 5.3.32 is the agreed endpoint. No Phase 5.3.33 or further work is included or authorized by this report.'}
 a.output.parent.mkdir(parents=True,exist_ok=True); a.output.write_text(json.dumps(result,indent=2),encoding='utf-8'); print(json.dumps(result,indent=2))
if __name__=='__main__': main()
