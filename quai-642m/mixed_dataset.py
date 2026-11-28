"""Explicit raw-prefix answer masks with one supervised terminal EOS, no packing."""
from pathlib import Path
import hashlib,json
import torch

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def encode(row,tok,max_length):
 prompt=tok(row['prompt'],add_special_tokens=False)['input_ids']
 target=tok(row['target'],add_special_tokens=False)['input_ids']
 assert target and tok.eos_token_id not in target and tok.bos_token_id not in target
 prefix=[]if prompt and prompt[0]==tok.bos_token_id else[tok.bos_token_id]
 ids=prefix+prompt+target+[tok.eos_token_id]
 start=len(prefix)+len(prompt)
 labels=[-100]*start+target+[tok.eos_token_id]
 assert len(ids)==len(labels)<=max_length,(row['id'],len(ids),max_length)
 assert labels[-1]==tok.eos_token_id and all(x==-100 for x in labels[:start])
 assert labels[start:]==ids[start:] and len(ids)-start==len(target)+1
 return ids,labels,start

class MixedDataset:
 def __init__(self,path,tokenizer,max_length=1024,overflow='error',supervision='all',target_scope='response'):
  assert overflow=='error'and supervision=='all'and target_scope=='response'
  self.path=Path(path);self.tokenizer=tokenizer;self.max_length=max_length
  self.rows=[json.loads(s)for s in self.path.open(encoding='utf-8')if s.strip()]
  self.encoded=[];self.stats={'accepted':len(self.rows),'overlong':0,'tokens':0,'supervised_tokens':0,'eos_targets':0,'packing':False}
  for row in self.rows:
   ids,labels,start=encode(row,tokenizer,max_length)
   self.encoded.append((torch.tensor(ids,dtype=torch.long),torch.tensor(labels,dtype=torch.long)))
   self.stats['tokens']+=len(ids);self.stats['supervised_tokens']+=len(ids)-start;self.stats['eos_targets']+=1
 def __len__(self):return len(self.rows)
 def __getitem__(self,i):
  ids,labels=self.encoded[i];n=len(ids)
  a=torch.full((self.max_length,),self.tokenizer.pad_token_id,dtype=torch.long)
  b=torch.full((self.max_length,),-100,dtype=torch.long);a[:n]=ids;b[:n]=labels
  return a,b
