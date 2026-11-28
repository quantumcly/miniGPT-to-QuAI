"""Token-normalized mixture, explicitly retaining stronger short-answer supervision."""
import torch
import torch.nn.functional as F
KIND_WEIGHTS={'math':2.0,'short-qa':4.0,'continuation':2.0,'replay':0.5}
def weighted_ce(logits,labels,row_weights,denominator):
 values=F.cross_entropy(logits[:,:-1].float().transpose(1,2),labels[:,1:],ignore_index=-100,reduction='none')
 w=torch.as_tensor(row_weights,device=values.device,dtype=values.dtype).unsqueeze(1)
 return(values*w).sum()/denominator

def test():
 torch.manual_seed(891);x=torch.randn(3,7,11,requires_grad=True);labels=torch.tensor([[-100,-100,2,4,7,1,-100],[-100,5,6,8,2,-100,-100],[-100,-100,2,3,4,5,1]])
 weights=[KIND_WEIGHTS["math"],KIND_WEIGHTS["short-qa"],KIND_WEIGHTS["replay"]];den=sum(w*int(y[1:].ne(-100).sum())for w,y in zip(weights,labels))
 a=weighted_ce(x,labels,weights,den);terms=[]
 for i in range(3):
  for j in range(1,7):
   if labels[i,j]!=-100:terms.append(-torch.log_softmax(x[i,j-1].float(),-1)[labels[i,j]]*weights[i]/den)
 b=sum(terms);assert torch.allclose(a,b,atol=1e-6)
 ga,=torch.autograd.grad(a,x,retain_graph=True);gb,=torch.autograd.grad(b,x);assert torch.allclose(ga,gb,atol=1e-7)
 assert ga[0,0].eq(0).all()and ga[1,4:].eq(0).all()
 return{'status':'passed','independent_scalar_CE_and_gradient':True,'prompt_and_pad_have_zero_gradient':True,'weights':KIND_WEIGHTS}
if __name__=='__main__':print(test())
