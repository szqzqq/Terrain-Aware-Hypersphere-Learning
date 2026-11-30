"""Synthetic correctness and safety tests, isolated from all user model files."""
from __future__ import annotations
import sys
sys.dont_write_bytecode=True
import csv
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
import numpy as np
import readonly_utils as u

class MathematicsTests(unittest.TestCase):
    def test_random_linear_projection_and_score_closure(self):
        rng=np.random.default_rng(734)
        x=rng.normal(size=(13,11));w=rng.normal(size=(7,11));c=rng.normal(size=7)
        z=x@w.T;s=np.sum((z-c)**2,axis=1)
        r=u.decompose(x,w,c,z,s,terrain_dim=3)
        self.assertTrue(np.allclose(r['recomposed_score_math'],s,atol=1e-12,rtol=1e-12))
        self.assertLess(r['projection_max_abs_error'].max(),1e-12)
    def test_zero_terrain_embedding_has_zero_direct_effect(self):
        x=np.array([[2.,0.]]);w=np.array([[1.,1.]]);c=np.array([.4]);z=x@w.T
        r=u.decompose(x,w,c,z,np.sum((z-c)**2,axis=1),1)
        self.assertEqual(float(r['terrain_delta_math'][0]),0)
    def test_zero_projection_weights_has_zero_direct_effect(self):
        x=np.array([[2.,100.]]);w=np.array([[1.,0.]]);c=np.array([0.]);z=x@w.T
        r=u.decompose(x,w,c,z,np.sum(z*z,axis=1),1)
        self.assertEqual(float(r['terrain_delta_math'][0]),0)
    def test_cross_term_can_outweigh_positive_energy(self):
        x=np.array([[2.,-1.]]);w=np.array([[1.,1.]]);c=np.array([0.]);z=x@w.T
        r=u.decompose(x,w,c,z,np.sum(z*z,axis=1),1)
        self.assertEqual(float(r['terrain_energy'][0]),1)
        self.assertEqual(float(r['terrain_cross_term'][0]),-4)
        self.assertEqual(float(r['terrain_delta_math'][0]),-3)
    def test_center_is_fixed_not_reallocated_or_reestimated(self):
        x=np.array([[2.,1.]]);w=np.array([[1.,1.]]);c=np.array([10.]);z=x@w.T
        r=u.decompose(x,w,c,z,np.sum((z-c)**2,axis=1),1)
        self.assertEqual(float(r['base_score_fixed_center_math'][0]),64)
        self.assertEqual(float(r['terrain_delta_math'][0]),-15)
        self.assertEqual(float(c[0]),10)
    def test_decompose_never_mutates_arrays(self):
        rng=np.random.default_rng(6)
        args=[rng.normal(size=(3,8)),rng.normal(size=(4,8)),rng.normal(size=4)]
        z=args[0]@args[1].T;s=((z-args[2])**2).sum(1)
        copies=[a.copy() for a in (*args,z,s)]
        u.decompose(*args,z,s,terrain_dim=2)
        self.assertTrue(all(np.array_equal(a,b) for a,b in zip((*args,z,s),copies)))
    def test_rejects_shape_mismatch(self):
        with self.assertRaises(u.AnalysisError):u.decompose(np.zeros((2,3)),np.zeros((5,4)),np.zeros(5),np.zeros((2,5)),np.zeros(2),1)
    def test_rejects_nonfinite(self):
        with self.assertRaises(u.AnalysisError):u.decompose([[np.nan,1]],[[1,1]],[0],[[0]],[0],1)
    def test_mask_cutoff_boundaries_unchanged(self):
        cases=[(0,u.GROUPS[0]),(.05,u.GROUPS[1]),(.0500001,u.GROUPS[2]),(.10,u.GROUPS[2]),(.20,u.GROUPS[3]),(1,u.GROUPS[4])]
        self.assertTrue(all(u.coverage_group(x)==g for x,g in cases))
    def test_reject_invalid_coverage(self):
        for x in (-.1,1.1,float('nan')):
            with self.assertRaises(u.AnalysisError):u.coverage_group(x)
    def test_small_score_error_does_not_allow_prediction_flip(self):
        a=u.compare_scores([.50000001],[.49999999],.5)
        self.assertEqual(a['score_rows_outside_tolerance'],0)
        self.assertFalse(a['passed']);self.assertEqual(a['prediction_mismatches'],1)
    def test_large_score_error_rejected(self):
        self.assertFalse(u.compare_scores([1],[1.1],.5)['passed'])

class EvidenceTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(prefix='terrain_distance_synthetic_')
        self.root=Path(self.tmp.name)
    def tearDown(self):self.tmp.cleanup()
    def csv(self,records):
        p=self.root/'pred.csv'
        with p.open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
        return p
    def basic(self):
        return [{'image_path':r'D:\original\image_1.h5','true_label':'0','anomaly_score':'.1','fixed_validation_threshold':'.5','pred_label':'0'},
                {'image_path':r'D:\original\image_2.h5','true_label':'1','anomaly_score':'.8','fixed_validation_threshold':'.5','pred_label':'1'}]
    def test_windows_paths_and_threshold_alias(self):
        rows,t=u.predictions(self.csv(self.basic()),expected_n=2,expected_positive=1)
        self.assertEqual(rows[0]['filename'],'image_1.h5');self.assertEqual(t,.5)
    def test_duplicate_names_rejected(self):
        r=self.basic();r[1]['image_path']=r[0]['image_path']
        with self.assertRaises(u.AnalysisError):u.predictions(self.csv(r),expected_n=2,expected_positive=1)
    def test_conflicting_thresholds_rejected(self):
        r=self.basic();r[1]['fixed_validation_threshold']='.6'
        with self.assertRaises(u.AnalysisError):u.predictions(self.csv(r),expected_n=2,expected_positive=1)
    def test_csv_and_frozen_json_mismatch_rejected(self):
        with self.assertRaises(u.AnalysisError):u.predictions(self.csv(self.basic()),{'threshold':.6,'threshold_source':'Validation'},2,1)
    def test_missing_frozen_evidence_rejected(self):
        r=self.basic()
        for x in r:x.pop('fixed_validation_threshold')
        with self.assertRaises(u.AnalysisError):u.predictions(self.csv(r),expected_n=2,expected_positive=1)
    def test_inconsistent_existing_prediction_rejected(self):
        r=self.basic();r[0]['pred_label']='1'
        with self.assertRaises(u.AnalysisError):u.predictions(self.csv(r),expected_n=2,expected_positive=1)
    def test_input_hash_changes_detected(self):
        p=self.root/'synthetic_original.txt';p.write_text('one');record=u.file_record(p);p.write_text('two')
        with self.assertRaises(u.AnalysisError):u.verify_file(record)
    def test_path_escape_blocked(self):
        with self.assertRaises(u.AnalysisError):u.out_path(u.OUTPUTS/'fake_run','../../outside.txt')
    def test_write_guard_preserves_external_file_bytes(self):
        p=self.root/'synthetic_original.txt';p.write_text('keep me');before=u.sha_file(p)
        code='import sys; from pathlib import Path; import readonly_utils as u; u.CACHE=u.CACHE/"selftest_guard_child"; u.OUTPUTS=u.CACHE/"outputs"; u.install_write_guard();\ntry:\n open(sys.argv[1],"w").write("bad")\nexcept u.AnalysisError:\n sys.exit(0)\nsys.exit(9)'
        r=subprocess.run([sys.executable,'-B','-c',code,str(p)],cwd=u.ROOT,capture_output=True,text=True)
        self.assertEqual(r.returncode,0,r.stdout+r.stderr);self.assertEqual(u.sha_file(p),before)
    def test_original_definitions_are_exact_and_cross_version_safe(self):
        self.assertEqual(u.verify_reference()['verified_definitions'],24)
    def test_bundled_real_prediction_schemas_are_supported(self):
        for name in ('AuxOn_matched','AuxOff_matched'):
            root=u.ROOT/'evidence'/name
            rows,t=u.predictions(root/'FINAL_TEST_predictions.csv',u.read_json(root/'FROZEN.json'))
            self.assertEqual(len(rows),800);self.assertEqual(sum(x['true_label'] for x in rows),71)

class NullDeviceRegressionTests(unittest.TestCase):
    def test_windows_explicit_null_aliases(self):
        aliases=['NUL','nul',bytes([110,117,108]),'\\\\.\\NUL','\\\\.\\NUL\\','//./NUL','//./nul/']
        self.assertTrue(all(u.is_null_device_for_open(x,'nt') for x in aliases))
    def test_regular_model_paths_are_not_null_devices(self):
        names=[r'D:\original\best_deep_svdd.pth',r'D:\original\NUL',r'D:\original\NUL.pth',
               r'\\server\share\NUL',r'\\?\D:\original\NUL',r'./NUL','NUL.pth','NUL.txt','null','NUL:','NUL\\child']
        self.assertFalse(any(u.is_null_device_for_open(x,'nt') for x in names))
    def test_other_devices_are_not_whitelisted(self):
        names=[r'\\.\PhysicalDrive0',r'\\.\COM1',r'\\.\CON',r'\\.\NUL\child','CON','AUX','PRN']
        self.assertFalse(any(u.is_null_device_for_open(x,'nt') for x in names))
    def test_posix_only_exact_devnull_is_allowed(self):
        self.assertTrue(u.is_null_device_for_open('/dev/null','posix'))
        for x in ['NUL',r'\\.\NUL','/tmp/NUL','/dev/null.txt','/dev/null/child']:
            self.assertFalse(u.is_null_device_for_open(x,'posix'))
    def test_exception_only_applies_to_open_not_removal(self):
        from unittest.mock import patch
        callbacks=[];classify=u.is_null_device_for_open
        saved_tmp=tempfile.tempdir
        try:
            with patch.dict(os.environ):
                with patch('sys.addaudithook',side_effect=callbacks.append):u.install_write_guard()
        finally:tempfile.tempdir=saved_tmp
        with patch.object(u,'is_null_device_for_open',side_effect=lambda p:classify(p,'nt')):
            callbacks[0]('open',('NUL','w',os.O_WRONLY))
            with self.assertRaises(u.AnalysisError):callbacks[0]('os.remove',('NUL',-1))
    def test_native_null_device_open_allowed(self):
        code='import os; import readonly_utils as u; u.install_write_guard();\nwith open(os.devnull,"wb") as f: f.write(b"discard")\nwith open(os.devnull,"rb") as f: assert f.read(1)==b""'
        r=subprocess.run([sys.executable,'-B','-c',code],cwd=u.ROOT,capture_output=True,text=True)
        self.assertEqual(r.returncode,0,r.stdout+r.stderr)
    def test_dependency_tempfiles_stay_in_analysis_cache(self):
        code='import tempfile; import readonly_utils as u; u.install_write_guard();\nwith tempfile.TemporaryDirectory() as d:\n assert u.within(d,u.CACHE)\n from pathlib import Path\n (Path(d)/"dependency.tmp").write_bytes(b"temporary")'
        r=subprocess.run([sys.executable,'-B','-c',code],cwd=u.ROOT,capture_output=True,text=True)
        self.assertEqual(r.returncode,0,r.stdout+r.stderr)
    def test_original_file_still_protected_after_null_open(self):
        with tempfile.TemporaryDirectory(prefix='nul_guard_synthetic_') as directory:
            original=Path(directory)/'fake_original_weight.pth';original.write_bytes(b'keep original weight bytes')
            before=u.sha_file(original)
            code='import os,sys; import readonly_utils as u; u.CACHE=u.CACHE/"selftest_guard_child"; u.OUTPUTS=u.CACHE/"outputs"; u.install_write_guard();\nwith open(os.devnull,"wb") as f: f.write(b"discard")\ntry:\n open(sys.argv[1],"wb").write(b"bad")\nexcept u.AnalysisError:\n sys.exit(0)\nsys.exit(9)'
            r=subprocess.run([sys.executable,'-B','-c',code,str(original)],cwd=u.ROOT,capture_output=True,text=True)
            self.assertEqual(r.returncode,0,r.stdout+r.stderr)
            self.assertEqual(u.sha_file(original),before)

def optional_torch_observer_test():
    needed=('torch','h5py','scipy','tqdm')
    if not all(importlib.util.find_spec(m) for m in needed):
        return {'status':'SKIPPED','reason':'No torch/h5py test environment here; real-weight inference is not validated.'}
    import torch
    import reference_core as core
    from model_reader import state_digest
    torch.manual_seed(17)
    model=core.DeepSVDD(core.Encoder(),center=torch.ones(512)*.05).eval()
    before=state_digest(model.state_dict());capture=[]
    with torch.inference_mode():
        x=torch.randn(2,14,128,128)
        plain=model(x)
        def observe(module,args):capture.append(args[0].detach().cpu().numpy().copy());return None
        handle=model.encoder.fc.register_forward_pre_hook(observe)
        hooked=model(x);handle.remove()
    if not all(torch.equal(plain[i],hooked[i]) for i in (0,1,2,3)) or state_digest(model.state_dict())!=before:
        raise AssertionError('Synthetic torch observer changed output/state.')
    p=u.decompose(capture[0],model.encoder.fc.weight.detach().numpy(),model.center.numpy(),hooked[1].numpy(),hooked[0].numpy())
    if not np.allclose(p['recomposed_score_math'],hooked[0].numpy(),atol=u.SCORE_ATOL,rtol=u.SCORE_RTOL):
        raise AssertionError('Synthetic torch decomposition failed.')
    return {'status':'PASSED','scope':'Random synthetic model only; no user checkpoint loaded or written.'}

def main():
    suite=unittest.TestSuite()
    for cls in (MathematicsTests,EvidenceTests,NullDeviceRegressionTests):suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(cls))
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():raise u.AnalysisError('合成自检失败。')
    extra=optional_torch_observer_test()
    print(json.dumps({'synthetic_tests':result.testsRun,'passed':result.wasSuccessful(),'torch_observer':extra,
                      'real_checkpoint_inference':'NOT RUN by this selftest'},ensure_ascii=False,indent=2))

if __name__=='__main__':main()
