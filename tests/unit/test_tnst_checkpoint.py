"""CPU exact interruption/restart test using the actual Poisson sampler."""
import json
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import neural_flow_style.optimization.checkpoint as tnst_checkpoint

import torch

from neural_flow_style.features.preprocessing import ROOT
from neural_flow_style.optimization.checkpoint import load_checkpoint, save_checkpoint
from neural_flow_style.validation.tests import reference_view_generator
from neural_flow_style.transport.footprint import poisson_views


class CheckpointTests(unittest.TestCase):
    def test_lossless_compression_preserves_fields_optimizer_and_rng(self):
        with tempfile.TemporaryDirectory() as tmp:
            rng = np.random.RandomState(941)
            fields = {'attributes': [torch.zeros(64, 3), torch.randn(31, 3)],
                      'optimizer': {'momentum': torch.arange(93).reshape(31, 3)}}
            expected_rng = rng.get_state()
            path = save_checkpoint(tmp, fields, rng, 1, 20, [1., 2.], {'test': 'gzip'}, compression=True)
            receipt = json.loads(path.with_suffix('.json').read_text())
            self.assertEqual(receipt['compression'], 'gzip-v1')
            loaded = load_checkpoint(Path(tmp) / 'checkpoint.json', rng, {'test': 'gzip'})
            for first, second in zip(fields['attributes'], loaded['fields']['attributes']):
                torch.testing.assert_close(first, second, atol=0, rtol=0)
            torch.testing.assert_close(fields['optimizer']['momentum'], loaded['fields']['optimizer']['momentum'], atol=0, rtol=0)
            np.testing.assert_array_equal(rng.get_state()[1], expected_rng[1])
            self.assertEqual(loaded['history'], [1., 2.])

    def test_poisson_and_fields_resume_exactly(self):
        rng,cls,_=reference_view_generator(777);field=torch.zeros(1,1,4,6,4)
        history=[]
        def advance(rng,field,history,count):
            for i in range(count):
                views=poisson_views(rng,cls)
                field=field+sum(p+t for p,t in views)
                history.append(views)
            return field,history
        field,history=advance(rng,field,history,2)
        with tempfile.TemporaryDirectory(dir=ROOT/'outputs') as d:
            path=save_checkpoint(d,[field],rng,0,2,history,{'config':'test'})
            final,whole=advance(rng,field,history.copy(),3)
            other,_,_=reference_view_generator(123)
            loaded=load_checkpoint(path,other,{'config':'test'})
            resumed,split=advance(other,loaded['fields'][0],loaded['history'],3)
            self.assertTrue(torch.equal(final,resumed));self.assertEqual(whole,split)
            with self.assertRaises(ValueError):load_checkpoint(path,other,{'config':'different'})
            Path(path).write_bytes(b'corrupted')
            with self.assertRaises(ValueError):load_checkpoint(path,other,{'config':'test'})

    def test_publication_failures_retain_valid_generation(self):
        # Simulate process failure at each publication seam, including a completed
        # pointer replacement whose caller never receives success.
        for failure in ('data', 'receipt', 'manifest', 'before_swap', 'after_swap'):
            with self.subTest(failure=failure), tempfile.TemporaryDirectory() as d:
                directory=Path(d);rng=np.random.RandomState(3);identity={'source':'v2'}
                old=save_checkpoint(d,[torch.zeros(1)],rng,0,1,[1],identity)
                old_bytes=old.read_bytes();old_receipt=old.with_suffix('.json').read_bytes()
                real_write=tnst_checkpoint._write_json;real_replace=tnst_checkpoint.os.replace
                def write(path,value):
                    if failure=='receipt' and 'sha256' in value:raise OSError('receipt interruption')
                    if failure=='manifest' and 'format_version' in value:raise OSError('manifest interruption')
                    return real_write(path,value)
                def replace(source,target):
                    if failure=='before_swap':raise OSError('pre-swap interruption')
                    real_replace(source,target)
                    if failure=='after_swap':raise OSError('post-swap interruption')
                with patch.object(tnst_checkpoint,'_write_json',side_effect=write), patch.object(tnst_checkpoint.os,'replace',side_effect=replace):
                    with self.assertRaises(OSError):
                        if failure=='data':
                            with patch.object(tnst_checkpoint.torch,'save',side_effect=OSError('data interruption')):
                                save_checkpoint(d,[torch.ones(1)],rng,0,2,[1,2],identity)
                        else:save_checkpoint(d,[torch.ones(1)],rng,0,2,[1,2],identity)
                restored=load_checkpoint(directory/'checkpoint.json',rng,identity)
                self.assertEqual(restored['next_step'],2 if failure=='after_swap' else 1)
                self.assertEqual(old.read_bytes(),old_bytes)
                self.assertEqual(old.with_suffix('.json').read_bytes(),old_receipt)
                self.assertEqual(load_checkpoint(old,rng,identity)['next_step'],1)
                manifest=json.loads((directory/'checkpoint.json').read_text())
                if failure=='after_swap':self.assertEqual(manifest['previous'],old.with_suffix('.json').name)

    def test_generation_and_manifest_load_and_helper_identity(self):
        with tempfile.TemporaryDirectory() as d:
            identity={'source':'same','checkpoint_sha256':'helper','poisson_source_sha256':'poisson'}
            rng=np.random.RandomState(1)
            first=save_checkpoint(d,[torch.zeros(1)],rng,0,1,[1],identity)
            second=save_checkpoint(d,[torch.ones(1)],rng,0,2,[1,2],identity)
            manifest=Path(d)/'checkpoint.json'
            self.assertEqual(load_checkpoint(manifest,rng,identity)['next_step'],2)
            self.assertEqual(load_checkpoint(first,rng,identity)['next_step'],1)
            self.assertEqual(load_checkpoint(second,rng,identity)['next_step'],2)
            for key in identity:
                changed={**identity,key:'changed'}
                with self.assertRaises(ValueError):load_checkpoint(manifest,rng,changed)
            second.write_bytes(b'corrupt newest')
            with self.assertRaises(ValueError):load_checkpoint(manifest,rng,identity)
            # No silent fallback/rewind; the prior immutable generation remains explicit.
            self.assertEqual(load_checkpoint(first,rng,identity)['next_step'],1)

    def test_receipt_progress_must_match_payload(self):
        with tempfile.TemporaryDirectory() as d:
            rng=np.random.RandomState(1);identity={'source':'test'}
            path=save_checkpoint(d,[torch.zeros(1)],rng,0,1,[1],identity)
            receipt_path=path.with_suffix('.json')
            receipt=json.loads(receipt_path.read_text());receipt['next_step']=20
            receipt_path.write_text(json.dumps(receipt))
            with self.assertRaisesRegex(ValueError,'progress mismatch'):load_checkpoint(path,rng,identity)

    def test_legacy_pair_is_read_only_and_never_rebound(self):
        with tempfile.TemporaryDirectory() as d:
            rng=np.random.RandomState(1);identity={'source':'old'}
            path=save_checkpoint(d,[torch.zeros(1)],rng,0,1,[1],identity)
            legacy=Path(d)/'checkpoint.pt';legacy.write_bytes(path.read_bytes())
            manifest=Path(d)/'checkpoint.json';manifest.write_bytes(path.with_suffix('.json').read_bytes())
            before=manifest.read_bytes()
            self.assertEqual(load_checkpoint(legacy,rng,identity)['next_step'],1)
            with self.assertRaises(ValueError):load_checkpoint(legacy,rng,{'source':'new'})
            with self.assertRaisesRegex(ValueError,'legacy'):save_checkpoint(d,[],rng,0,2,[],identity)
            self.assertEqual(manifest.read_bytes(),before)


if __name__=='__main__':unittest.main()
