"""Stage-specific FP32 save contract; frozen model implementation is imported."""
import os,json,hashlib,random,time,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent/'src'))
import numpy as np
import torch
from trainer.chat_training import tokenizer_fingerprint
from trainer.chat_adapters import native_state_dict

FORMAT='chat_portable_fp32_v1'
def digest(path):
    with open(path,'rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
def atomic_json(path,value):
    path=Path(path);tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8');os.replace(tmp,path)
def restore_extra_rng(state):
    assert state['checkpoint_format']==FORMAT
    random.setstate(state['python_rng'])
    n=state['numpy_rng'];np.random.set_state((n['algorithm'],np.array(n['keys'],dtype=np.uint32),n['pos'],n['has_gauss'],n['cached_gaussian']))
def save_policy(model,tokenizer,directory,stage,optimizer=None,progress=None):
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    assert optimizer is not None and all(p.dtype==torch.float32 for p in model.parameters())
    metadata={'config':model.config.to_dict(),'stage':stage,'tokenizer_sha256':tokenizer_fingerprint(tokenizer),'adaptation':{'type':'full'}}
    n=np.random.get_state()
    weights=native_state_dict(model)
    state={'checkpoint_format':FORMAT,'model':weights,'optimizer':optimizer.state_dict(),'progress':progress,'metadata':metadata,
        'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all(),
        'python_rng':random.getstate(),'numpy_rng':{'algorithm':n[0],'keys':n[1].tolist(),'pos':n[2],'has_gauss':n[3],'cached_gaussian':n[4]},'mps_rng':None}
    snap=directory/'snapshots'/f"step-{progress['step']:06d}"
    assert not snap.exists(),f'Snapshot already exists: {snap}'
    snap.mkdir(parents=True)
    torch.save(weights,snap/'model.pth.tmp');os.replace(snap/'model.pth.tmp',snap/'model.pth')
    torch.save(state,snap/'training.pt.tmp');os.replace(snap/'training.pt.tmp',snap/'training.pt')
    atomic_json(snap/'model.json',metadata)
    record={'step':progress['step'],'epoch':progress['epoch'],'cursor':progress['cursor'],'target_tokens_seen':progress['target_tokens_seen'],
        'sha256':digest(snap/'training.pt'),'model_sha256':digest(snap/'model.pth'),'bytes':(snap/'training.pt').stat().st_size,'saved_epoch':time.time(),'checkpoint_format':FORMAT}
    atomic_json(snap/'snapshot.json',record)
    for name in ('training.pt','model.pth','model.json'):
        tmp=directory/(name+'.link');tmp.unlink(missing_ok=True);os.link(snap/name,tmp);os.replace(tmp,directory/name)
    atomic_json(directory/'checkpoint.json',record)
    snapshots=sorted((directory/'snapshots').glob('step-*'))
    for old in snapshots[:-2]:
        assert old.parent.resolve()==(directory/'snapshots').resolve()
        allowed={'training.pt','model.pth','model.json','snapshot.json','development.json'}
        assert set(x.name for x in old.iterdir())<=allowed
        for leaf in old.iterdir():leaf.unlink()
        old.rmdir()
        with (directory/'retention-audit.jsonl').open('a') as log:log.write(json.dumps({'pruned':str(old),'epoch':time.time(),'limit':2})+'\n')
    print(json.dumps({'event':'portable_checkpoint_saved',**record}),flush=True)
