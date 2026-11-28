# QuAI naming migration, 2026-10-30. See docs/ACKNOWLEDGEMENTS.md.
"""Portability contract and canonical optimizer acceptance, using tiny fixtures."""
import copy
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
import torch
from transformers import AutoTokenizer
from dataset.pretrain_corpus import TokenCorpus, write_corpus
from model.model_quai import QuAIConfig, QuAIForCausalLM
from trainer.chat_training import save_policy, tokenizer_fingerprint
from trainer.cpu_adamw import CPUAdamW
from trainer.portable_optimizer import PortableGPUAdamW, validate_canonical
from trainer.portable_state import semantic_contract, validate_resume
from trainer.pretrain_engine import main

ROOT = Path(__file__).resolve().parents[1]


def fixture(path):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(ROOT/'model', local_files_only=True)
    cfg = QuAIConfig(hidden_size=64, num_hidden_layers=2, num_attention_heads=1,
        num_key_value_heads=1, head_dim=64, intermediate_size=128,
        max_position_embeddings=128, use_moe=True, num_experts=8,
        num_experts_per_tok=1, moe_intermediate_size=128, attention_backend='math',
        router_aux_loss_coef=0., router_diagnostics=False)
    torch.manual_seed(20261029)
    save_policy(QuAIForCausalLM(cfg), tok, path/'init', 'portability_fixture_only')
    (path/'model-config.json').write_text(json.dumps(cfg.to_dict()), encoding='utf-8')
    rows = [{'text': ('测试数据与数字。 Water is important. '* (i%3+1))+str(i),
             'source': 'fixture'} for i in range(32)]
    fp = tokenizer_fingerprint(tok)
    write_corpus(rows, path/'train', tok, 128, fp)
    write_corpus([{'text':'独立验证文本。 A separate document.', 'source':'fixture'}],
                 path/'val', tok, 128, fp)
    return path


def arguments(path, device='cpu'):
    path = Path(path)
    return ['--init',str(path/'init/model.pth'),'--config',str(path/'model-config.json'),
        '--corpus',str(path/'train'),'--validation-corpus',str(path/'val'),
        '--device',device,'--precision','float32','--attention-backend','math',
        '--optimizer','cpu-adamw','--router-load-guard','--batch-size','1',
        '--accumulation-steps','4','--micro-token-budget','128','--seed','20261029',
        '--epochs','1','--save-every','1','--validation-every','128','--audit-every','128',
        '--log-every','128']


class PortableTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = fixture(Path(self.tmp.name)/'fixture')

    def tearDown(self):
        self.tmp.cleanup()

    def run_engine(self, args):
        with redirect_stdout(io.StringIO()):
            main(args)

    def seed_legacy(self):
        out = self.path/'legacy'
        self.run_engine(arguments(self.path)+['--output',str(out),'--max-updates','1'])
        state = torch.load(out/'training.pt', map_location='cpu', weights_only=True)
        manifest = self.path/'trusted-legacy.json'
        manifest.write_text(json.dumps(state['settings']['source_sha256']), encoding='utf-8')
        return out, state, manifest

    def test_legacy_import_and_new_path_microbatch_resume_preserve_clocks_and_cpu_state(self):
        legacy, _, trusted = self.seed_legacy()
        out = self.path/'portable'
        args = arguments(self.path)+['--portable','--output',str(out)]
        self.run_engine(args+['--import-legacy',str(legacy/'training.pt'),
            '--legacy-source-manifest',str(trusted),'--max-updates','2'])
        first = torch.load(out/'training.pt', map_location='cpu', weights_only=True)
        validate_canonical(first['optimizer'])
        self.assertEqual(first['step'],2)
        self.assertEqual(first['cursor'],8)
        self.run_engine(args+['--resume','--micro-token-budget','512','--max-updates','3'])
        state = torch.load(out/'training.pt', map_location='cpu', weights_only=True)
        self.assertEqual(state['step'],3)
        self.assertEqual(state['cursor'],12)
        self.assertGreater(state['tokens_seen'],first['tokens_seen'])
        self.assertEqual(state['router_load_state']['last_step'],3)
        self.assertEqual(len(state['lineage']),2)
        self.assertEqual(len(state['runtime_history']),2)
        self.assertTrue(all(x.device.type=='cpu' and x.dtype==torch.float32 for x in state['model'].values()))

    def test_changed_learning_rate_and_update_boundary_are_rejected(self):
        legacy, _, trusted = self.seed_legacy()
        common=arguments(self.path)+['--portable','--import-legacy',str(legacy/'training.pt'),
            '--legacy-source-manifest',str(trusted),'--max-updates','2']
        with self.assertRaisesRegex(ValueError,'contract differs'):
            self.run_engine(common+['--output',str(self.path/'bad-lr'),'--learning-rate','.003'])
        with self.assertRaisesRegex(ValueError,'contract differs'):
            self.run_engine(common+['--output',str(self.path/'bad-batch'),'--accumulation-steps','8'])

    def test_wrong_legacy_source_and_corrupt_visited_prefix_are_rejected(self):
        legacy,state,trusted=self.seed_legacy()
        s=state['settings'];c=TokenCorpus(self.path/'train',s['tokenizer_fingerprint'])
        with self.assertRaisesRegex(ValueError,'source identity'):
            validate_resume(state,s,c,{'unknown':'bad'})
        bad=copy.deepcopy(state);bad['visited'][0]=~bad['visited'][0]
        with self.assertRaisesRegex(ValueError,'Visited prefix'):
            validate_resume(bad,s,c,state['settings']['source_sha256'])
        c.close()

    @unittest.skipUnless(torch.cuda.is_available(),'CUDA acceptance runs on the rented GPU')
    def test_cpu_to_fused_cuda_to_cpu_preserves_moments_and_can_take_next_step(self):
        p=torch.nn.Parameter(torch.tensor([1.,-2.]))
        cpu=CPUAdamW([p],lr=1e-4,weight_decay=.1)
        p.grad=torch.tensor([.25,-.5]);cpu.step()
        before=cpu.state_dict()
        q=torch.nn.Parameter(p.detach().cuda())
        gpu=PortableGPUAdamW([q],lr=1e-4,weight_decay=.1)
        gpu.load_state_dict(before)
        uploaded=gpu.state_dict()
        for name in ('exp_avg','exp_avg_sq'):
            self.assertTrue(torch.equal(before['state'][0][name],uploaded['state'][0][name]))
        q.grad=torch.tensor([.1,.2],device='cuda');gpu.step()
        back=gpu.state_dict();validate_canonical(back)
        self.assertEqual(back['state'][0]['step'],2)
        r=torch.nn.Parameter(q.detach().cpu())
        restored=CPUAdamW([r],lr=1e-4,weight_decay=.1);restored.load_state_dict(back)
        r.grad=torch.tensor([.3,.4]);restored.step()
        self.assertEqual(restored.state_dict()['state'][0]['step'],3)


if __name__=='__main__':unittest.main()
