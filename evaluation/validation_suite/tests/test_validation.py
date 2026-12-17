"""Meaningful non-neural checks. All data here are synthetic temporary fixtures."""
import ast
import csv
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from validation_core import image_paths, read_rgb, pixel_digest, score_images, sha256
from overlap_audit import phash, orientations, compare, fingerprint
from paired_analysis import paired_differences, interval
from retrain_ablation import capacity
from frozen.proven_visual_adapter import pad_jdec


def run(script,*args):
    return subprocess.run([sys.executable,str(ROOT/script),*map(str,args)],
                          capture_output=True,text=True,cwd=ROOT)


class IntegrityChecks(unittest.TestCase):
    def test_frozen_psnrb_is_exact_uploaded_snapshot(self):
        self.assertEqual(sha256(ROOT/'frozen/psnrb_local.py'),
                         '091f7467dcc2ab681ed33487bd18b03b0fbd11aa166685c70892edef264ca21a')

    def test_symlinks_and_cycles_are_visible(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'images').mkdir()
            Image.fromarray(np.zeros((16,16,3),np.uint8)).save(root/'images/a.png')
            (root/'bad.png').symlink_to(root/'missing.png')
            (root/'images/loop').symlink_to(root,target_is_directory=True)
            paths,excluded=image_paths(root)
            self.assertEqual(len(paths),1)
            self.assertEqual({r['reason'] for r in excluded},{'broken_symlink','directory_symlink_cycle'})

    def test_phash_detects_rotated_candidate_without_calling_it_exact(self):
        rgb=np.random.default_rng(2).integers(0,256,(49,37,3),dtype=np.uint8)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'train').mkdir();(root/'test').mkdir()
            Image.fromarray(rgb).save(root/'train/a.png')
            Image.fromarray(np.rot90(rgb)).save(root/'test/b.png')
            a=fingerprint(root/'train/a.png',root/'train','TRAIN','pillow')
            b=fingerprint(root/'test/b.png',root/'test','LIVE1','pillow',True)
            exact,candidates=compare([a],[b],0)
            self.assertEqual(exact,[])
            self.assertEqual(candidates[0]['hamming_distance'],0)
            self.assertFalse(candidates[0]['exact_pixels'])

    def test_phash_reference_if_imagehash_installed(self):
        try:import imagehash
        except ImportError:self.skipTest('Optional external ImageHash reference is not installed')
        rng=np.random.default_rng(8)
        for shape in [(31,47,3),(64,64,3),(17,35,3)]:
            rgb=rng.integers(0,256,shape,dtype=np.uint8)
            self.assertEqual(f'{phash(rgb):016x}',str(imagehash.phash(Image.fromarray(rgb))))

    def test_jdec_grid_handles_odd_source_extent_after_jpeg_padding(self):
        y=np.zeros((1,62,78,8,8),np.float32)
        c=np.zeros((2,31,39,8,8),np.float32)
        yy,cc=pad_jdec(y,c)
        self.assertEqual(yy.shape,(1,70,84,8,8))
        self.assertEqual(cc.shape,(2,35,42,8,8))
        self.assertEqual(yy.shape[1],2*cc.shape[1])

    def test_conditioner_is_capacity_matched(self):
        c=capacity()
        self.assertEqual(c['original_spline_parameters'],408576)
        self.assertEqual(c['mlp_hidden'],1530)
        self.assertEqual(c['mlp_parameters'],408638)
        self.assertLess(abs(c['relative_difference_percent']),.02)

    def test_training_plan_includes_reference_at_each_seed(self):
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)/'never_created'
            result=run('retrain_ablation.py','--epochs',3,'--lr',5e-7,'--out',out,'--plan')
            self.assertEqual(result.returncode,0,result.stderr)
            plan=json.loads(result.stdout)
            self.assertEqual(len(plan['jobs']),6)
            self.assertEqual(sum(j['variant']=='full' for j in plan['jobs']),2)
            self.assertFalse(out.exists())


class StatisticsChecks(unittest.TestCase):
    def rows(self):
        out=[]
        for i in range(5):
            for method,value in [('QAMR',4.),('FBCNN',3.)]:
                out.append(dict(image=str(i),method=method,psnr_rgb=value,
                                input_sha256=str(i),reference_sha256='ref'+str(i),protocol_id='p'))
        return out

    def test_constant_paired_difference(self):
        d=paired_differences(self.rows(),'QAMR','FBCNN','psnr_rgb')
        np.testing.assert_array_equal(d,np.ones(5))
        self.assertEqual(interval(d,1,1000,.95)[:2],(1.,1.))

    def test_reject_unmatched_bitstream(self):
        rows=self.rows();rows[1]['input_sha256']='different'
        with self.assertRaisesRegex(ValueError,'Unmatched'):
            paired_differences(rows,'QAMR','FBCNN','psnr_rgb')

    def test_reject_missing_or_duplicate_pair(self):
        with self.assertRaises(ValueError):paired_differences(self.rows()[:-1],'QAMR','FBCNN','psnr_rgb')
        rows=self.rows();rows.append(rows[0].copy())
        with self.assertRaises(ValueError):paired_differences(rows,'QAMR','FBCNN','psnr_rgb')

    def test_bootstrap_is_reproducible(self):
        d=np.random.default_rng(4).normal(.2,.1,29)
        a=interval(d,123,3000,.95);b=interval(d,123,3000,.95)
        self.assertEqual(a,b)
        self.assertLess(a[0],float(d.mean()));self.assertGreater(a[1],float(d.mean()))


class OpenCVChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:import cv2
        except ImportError:raise unittest.SkipTest('OpenCV not installed in this runtime')

    def test_metrics_identity_and_blocking_orientation(self):
        from frozen.psnrb_local import calculate_psnrb
        rgb=np.random.default_rng(9).integers(0,256,(32,32,3),dtype=np.uint8)
        values=score_images(rgb,rgb.copy())
        self.assertEqual(values['psnr_rgb'],99.)
        self.assertAlmostEqual(values['ssim_rgb'],1.,places=12)
        flat=np.zeros((32,32,3),np.uint8);step=flat.copy();step[:,8:16]=64;step[:,24:32]=64
        values=score_images(flat,step)
        self.assertLess(values['psnr_b_local'],values['psnr_rgb'])

    def test_shared_jpeg_is_deterministic_and_preserves_scored_extent(self):
        from jpeg_calibration import prepare_record
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);rgb=np.random.default_rng(1).integers(0,256,(488,610,3),dtype=np.uint8)
            Image.fromarray(rgb).save(root/'source.png')
            first,scores=prepare_record(root/'source.png','sample',root/'a.jpg',10)
            second,_=prepare_record(root/'source.png','sample',root/'b.jpg',10)
            self.assertEqual(first['jpeg_sha256'],second['jpeg_sha256'])
            self.assertEqual((first['jpeg_height'],first['jpeg_width']),(496,624))
            self.assertEqual((first['height'],first['width']),(488,610))
            self.assertEqual(first['reference_pixel_sha256'],pixel_digest(rgb))
            self.assertTrue(all(np.isfinite(v) for v in scores.values()))

    def test_complete_synthetic_calibration_and_overlap(self):
        """Exercise split completeness, the entire CLI and all 12 QF groups."""
        from validation_core import DATASETS
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);data=root/'data';train=root/'train';train.mkdir()
            rng=np.random.default_rng(18)
            for dataset in ['LIVE1','BSDS500','Urban100','Kodak24']:
                relative,count=DATASETS[dataset];folder=data/relative;folder.mkdir(parents=True)
                for i in range(count):
                    rgb=rng.integers(0,256,(24,27,3),dtype=np.uint8)
                    Image.fromarray(rgb).save(folder/f'image_{i:03d}.png')
            first=data/'LIVE1/image_000.png'
            shutil.copyfile(first,train/'exact.png')
            with Image.open(first) as im:
                Image.fromarray(np.rot90(np.asarray(im))).save(train/'rotated.png')
            audit=run('overlap_audit.py','--train-root',train,'--data-root',data,
                      '--include-kodak','--out',root/'audit')
            self.assertEqual(audit.returncode,3,audit.stderr)
            report=json.loads((root/'audit/report.json').read_text())
            self.assertTrue(report['complete']);self.assertGreaterEqual(report['exact_matches'],1)
            self.assertEqual(report['test_counts']['BSDS500']['decoded'],200)
            cal=run('jpeg_calibration.py','--data-root',data,'--out',root/'cal','--min-free-mib',0)
            self.assertEqual(cal.returncode,0,cal.stderr[-4000:])
            manifest=json.loads((root/'cal/manifest.json').read_text())
            self.assertTrue(manifest['complete']);self.assertEqual(len(manifest['groups']),12)
            with (root/'cal/jpeg_per_image.csv').open() as stream:
                rows=list(csv.DictReader(stream))
            self.assertEqual(len(rows),1316)
            self.assertEqual(len({(r['dataset'],r['qf'],r['image']) for r in rows}),1316)
            self.assertTrue((root/'cal/jpeg_vs_published.csv').is_file())
            resumed=run('jpeg_calibration.py','--data-root',data,'--out',root/'cal',
                        '--min-free-mib',0,'--resume')
            self.assertEqual(resumed.returncode,0,resumed.stderr[-3000:])
            self.assertEqual(len(json.loads((root/'cal/manifest.json').read_text())['groups']),12)
            changed=next((root/'cal/shared_jpeg/LIVE1/QF10').glob('*.jpg'))
            changed.write_bytes(b'corrupted test input')
            rejected=run('jpeg_calibration.py','--data-root',data,'--out',root/'cal',
                         '--min-free-mib',0,'--resume')
            self.assertNotEqual(rejected.returncode,0)

    def test_baseline_orchestrator_and_resume_with_synthetic_workers(self):
        """Test orchestration only. Stub workers perform no neural inference."""
        from jpeg_calibration import prepare_record
        from validation_core import atomic_json
        import paired_benchmark
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);project=root/'project';baselines=root/'baselines'
            project.mkdir();source=root/'source.png'
            Image.fromarray(np.random.default_rng(42).integers(0,256,(24,27,3),dtype=np.uint8)).save(source)
            item,_=prepare_record(source,'fixture',root/'shared.jpg',10)
            manifest=root/'manifest.json'
            atomic_json(manifest,{'complete':True,'protocol_id':'synthetic_fixture',
                'groups':[{'dataset':'FIXTURE','qf':10,'complete':True,'expected_count':1,'images':[item]}]})
            checkpoint=root/'test_only.pth';checkpoint.write_text('SYNTHETIC TEST FIXTURE; NOT MODEL WEIGHTS')
            for name in ['model_qamr_v12.py','cubic_bspline_kan.py','dataset_bitstream_libjpeg.py','benchmark_qamr_recheck.py']:
                (project/name).write_text('# Synthetic dependency fixture\n')
            for name in ['FBCNN/model_zoo/fbcnn_color.pth','FBCNN/models/network_fbcnn.py',
                         'JDEC/jdec.pth','JDEC/models/JDEC.py','JDEC/models/swinirv2.py','JDEC/infer_jdec_qf10.py']:
                p=baselines/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text('synthetic')
            class SyntheticWorker:
                calls=0
                def __init__(self,command,**kwargs):
                    self.stdout=iter(['Synthetic worker fixture; no neural inference\n'])
                    method=command[command.index('--worker')+1]
                    folder=Path(command[command.index('--worker-out')+1])
                    rgb=read_rgb(folder/'input_jpeg/fixture.jpg')[:24,:27]
                    Image.fromarray(rgb).save(folder/method/'fixture.png')
                    SyntheticWorker.calls+=1
                def __enter__(self):return self
                def __exit__(self,*args):pass
                def wait(self):return 0
            command=['paired_benchmark.py','--manifest',str(manifest),'--project',str(project),
                     '--checkpoint',str(checkpoint),'--baselines',str(baselines),
                     '--benches','FIXTURE','--out',str(root/'paired'),'--min-free-mib','0']
            with patch.object(sys,'argv',command),patch.object(paired_benchmark.subprocess,'Popen',SyntheticWorker):
                paired_benchmark.main()
            self.assertEqual(SyntheticWorker.calls,3)
            self.assertTrue(json.loads((root/'paired/run_state.json').read_text())['complete'])
            with patch.object(sys,'argv',command+['--resume']),patch.object(paired_benchmark.subprocess,'Popen',SyntheticWorker):
                paired_benchmark.main()
            self.assertEqual(SyntheticWorker.calls,3)


class TorchCPUChecks(unittest.TestCase):
    def test_variants_forward_backward_and_strict_state(self):
        try:import torch
        except ImportError:self.skipTest('PyTorch is unavailable; neural paths not tested')
        import gc
        sys.path.insert(0,str(ROOT/'frozen'))
        import model_qamr_v12 as architecture
        from retrain_ablation import configure_variant
        from losses_joint_metric_etaexp import JointMetricLoss
        from losses_qc_experiment import quantization_cell_loss
        torch.set_num_threads(2)
        architecture._USE_CHECKPOINT=True
        expected_full=46621525
        for variant in ['full','offsets_off','conditioner_mlp']:
            torch.manual_seed(9)
            model=configure_variant(architecture.QAMRNetBitstreamV11(128),variant,9)
            count=sum(p.numel() for p in model.parameters())
            if variant=='full':self.assertEqual(count,expected_full)
            elif variant=='conditioner_mlp':self.assertEqual(count,expected_full+62)
            else:self.assertLess(count,expected_full)
            rgb=torch.full((1,3,32,32),.5)
            yq=torch.zeros(1,64,4,4);cq=torch.zeros(1,128,2,2)
            ql=torch.full((1,8,8),16.);qc=torch.full((1,8,8),16.);stats=torch.zeros(1,10);stats[0,0]=.1
            pred,oy,_,oc,crgb,_=model(rgb,yq,cq,ql,qc,stats)
            self.assertEqual(tuple(pred.shape),(1,3,32,32))
            self.assertEqual(tuple(oy.shape),(1,64,4,4))
            loss,_=JointMetricLoss()(pred,rgb,yq,cq,ql,qc,oy,oc,crgb)
            extra,_,_=quantization_cell_loss(pred,rgb,yq,cq,ql,qc)
            total=loss+.01*extra
            self.assertTrue(torch.isfinite(total).item())
            total.backward()
            self.assertTrue(torch.isfinite(model.tail.weight.grad).all().item())
            self.assertGreater(model.tail.weight.grad.abs().sum().item(),0.)
            # Rebuild the exact architecture before strict loading, as evaluator does.
            clone=configure_variant(architecture.QAMRNetBitstreamV11(128),variant,9)
            clone.load_state_dict(model.state_dict(),strict=True)
            del clone,model,pred,loss,extra,total,oy,oc,crgb
            gc.collect()


if __name__=='__main__':unittest.main(verbosity=2)
