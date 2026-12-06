"""CPU interrupted optimizer test with real rectangular transport/autograd/views."""
import tempfile
import unittest

import torch

from neural_flow_style.features.preprocessing import ROOT
from neural_flow_style.transport.primitives import potential_velocity
from neural_flow_style.optimization.checkpoint import load_checkpoint, save_checkpoint
from neural_flow_style.validation.tests import reference_view_generator
from neural_flow_style.transport.footprint import poisson_views, render_footprint, rotate_physical
from neural_flow_style.transport.operators import maccormack, transport_gradients


class OptimizerCheckpointTests(unittest.TestCase):
    def test_autograd_temporal_updates_resume_exactly(self):
        torch.set_num_threads(2);torch.manual_seed(5)
        sources=[torch.rand(1,1,8,12,8,dtype=torch.float64) for _ in range(2)]
        fields=[torch.zeros_like(s) for s in sources]
        velocity=torch.zeros(1,3,8,12,8,dtype=torch.float64);velocity[:,0]=.003
        rng,cls,_=reference_view_generator(777)
        def steps(fields,rng,history,count):
            for _ in range(count):
                updates=[];views=[]
                for source,field in zip(sources,fields):
                    field=field.detach().requires_grad_();view=poisson_views(rng,cls)[0];views.append(view)
                    image=render_footprint(rotate_physical(maccormack(source,potential_velocity(field)),*view))
                    gradient,=torch.autograd.grad(image.square().mean(),field)
                    updates.append(-gradient*.0001)
                aligned=transport_gradients(updates,[velocity],1)
                fields=[(f.detach()+u.detach()) for f,u in zip(fields,aligned)]
                history.append(views)
            return fields,history
        fields,history=steps(fields,rng,[],2)
        with tempfile.TemporaryDirectory(dir=ROOT/'outputs') as directory:
            path=save_checkpoint(directory,fields,rng,0,2,history,{'case':'optimizer'})
            expected,expected_history=steps(fields,rng,history.copy(),3)
            other,_,_=reference_view_generator(12)
            restored=load_checkpoint(path,other,{'case':'optimizer'})
            actual,actual_history=steps(restored['fields'],other,restored['history'],3)
            self.assertEqual(expected_history,actual_history)
            self.assertTrue(all(torch.equal(a,b) for a,b in zip(expected,actual)))


if __name__=='__main__':unittest.main()
