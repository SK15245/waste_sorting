"""Serializable DINOv2 classifiers and image inference for the accuracy experiment."""
import paths
import numpy as np
import torch
from pathlib import Path
from PIL import Image
from torch import nn

from waste_cnn import INFERENCE, load_checkpoint
from waste_dino import DINO_INPUT, SIZE, crop_view, encoder


def active_accuracy_checkpoint(results):
    folder=results/'accuracy_runs'
    pointer=folder/'active_run.txt'
    if not pointer.is_file():
        return None
    name=pointer.read_text(encoding='utf-8').strip()
    if not name or Path(name).name!=name or name in {'.','..'}:
        raise ValueError('Invalid accuracy run name')
    path=folder/name/'deployed.pt'
    return path if path.is_file() else None


def mlp(width, classes):
    return nn.Sequential(nn.Dropout(.15),nn.Linear(width,384),nn.LayerNorm(384),nn.GELU(),
                         nn.Dropout(.25),nn.Linear(384,classes))


class MaterialAdapter(nn.Module):
    """Learn a local correction to material logits near the new training examples."""
    def __init__(self, support, anchors, classes, kernel=False):
        super().__init__()
        self.register_buffer('support', support)
        self.register_buffer('anchors', anchors)
        self.use_kernel = kernel
        width = support.shape[1] + (len(support) if kernel else 0)
        self.linear = nn.Linear(width, classes, bias=False)
        nn.init.zeros_(self.linear.weight)

    @staticmethod
    def normalize(x):
        return torch.cat([nn.functional.normalize(block) for block in x.split(768, dim=1)], dim=1) / 2

    def gated_features(self, x):
        x = self.normalize(x)
        similarities = x @ self.support.T
        near_examples = similarities.amax(dim=1, keepdim=True)
        near_originals = (x @ self.anchors.T).amax(dim=1, keepdim=True)
        gate = ((near_examples - near_originals + .10) / .20).clamp(0, 1)
        if self.use_kernel:
            radial = (8*(similarities-1)).exp() / (self.support.shape[0]**.5)
            x = torch.cat((x,radial),dim=1)
        return x * gate

    def forward(self, x):
        return self.linear(self.gated_features(x))

    @classmethod
    def restore(cls, state):
        weight = state['linear.weight']
        kernel = weight.shape[1] != state['support'].shape[1]
        model = cls(state['support'], state['anchors'], weight.shape[0], kernel)
        model.load_state_dict(state)
        return model


class FeatureHead(nn.Module):
    def __init__(self, payload):
        super().__init__()
        self.kind=payload['kind']
        if self.kind == 'ensemble':
            self.experts = nn.ModuleList(FeatureHead(part) for part in payload['parts'])
            self.spans = payload['spans']
            return
        self.register_buffer('mean',payload['mean'])
        self.register_buffer('scale',payload['scale'])
        if self.kind=='mlp':
            self.net=mlp(self.mean.numel(),payload['classes'])
            self.net.load_state_dict(payload['state'])
        else:
            self.register_buffer('weight',payload['weight'])
            self.register_buffer('bias',payload['bias'])
        if self.kind=='rbf':
            self.register_buffer('centers',payload['centers'])
            self.gamma=payload['gamma']

    def forward(self, x):
        if self.kind == 'ensemble':
            scores = [expert(x[:, start:end]) for expert, (start, end) in zip(self.experts, self.spans)]
            return torch.stack(scores).mean(0)
        x=(x-self.mean)/self.scale
        if self.kind=='mlp':
            return self.net(x)
        if self.kind=='rbf':
            dist=torch.cdist(x,self.centers).square()
            x=(-self.gamma*dist).exp()
        return x@self.weight.T+self.bias


class ImageClassifier:
    def __init__(self, root, path):
        self.device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        cfg=torch.load(path,map_location='cpu',weights_only=True)
        self.dino=encoder(root,self.device)
        self.head=FeatureHead(cfg['head']).to(self.device).eval()
        self.labels=cfg['labels']
        self.material_adapter = None
        self.container_adapter = None
        container = path.parent / 'containers' / 'adapter.pt'
        if path.name == 'deployed.pt' and container.is_file():
            saved = torch.load(container, map_location='cpu', weights_only=True)
            if saved['labels'] != self.labels or saved['parent_run'] != path.parent.name:
                raise ValueError('Container adapter does not match this model')
            self.container_adapter = MaterialAdapter.restore(saved['state']).to(self.device).eval()
        adapted = path.parent / 'material' / 'adapter.pt'
        if path.name == 'deployed.pt' and adapted.is_file():
            payload = torch.load(adapted, map_location='cpu', weights_only=True)
            if payload['labels'] != self.labels or payload['parent_run'] != path.parent.name:
                raise ValueError('Material adapter does not match this model')
            self.material_adapter = MaterialAdapter.restore(payload['state']).to(self.device).eval()
        self.weight=cfg['dino_weight']
        self.crop_weight=cfg['crop_weight']
        self.temperature=cfg['temperature']
        self.threshold=cfg['threshold']
        self.tuned=None
        self.mix=cfg.get('tuned_mix',0.)
        if 'tuned_state' in cfg:
            from refine_accuracy import TunedBlock
            self.tuned=TunedBlock(self.dino,len(self.labels)).to(self.device).eval()
            self.tuned.load_state_dict(cfg['tuned_state'])
        self.cnn=None
        self.siglip=None
        if cfg.get('include_siglip',False):
            from waste_siglip import vision_model
            self.siglip=vision_model(root,self.device)
        self.name = 'DINOv2 + SigLIP2' if self.siglip is not None else 'DINOv2'
        if self.head.kind == 'ensemble':
            self.name += ' · tổ hợp ba mạng nơ-ron'
        if self.material_adapter is not None:
            self.name += ' · đã học thêm ảnh vật liệu in hình'
        if self.container_adapter is not None:
            self.name += ', chai và lon'
        if self.weight<1:
            cnn,labels,_,_=load_checkpoint(paths.checkpoint_file(root, cfg['cnn_path']))
            if labels!=self.labels: raise ValueError('Ensemble label mismatch')
            self.cnn=cnn.to(self.device)

    def predict(self, image, explain=False):
        from refine_accuracy import prefix
        views=[image] if self.crop_weight==0 else [image,crop_view(image)]
        px=torch.stack([DINO_INPUT(im) for im in views]).to(self.device)
        with torch.no_grad():
            explain_fixed=explain and self.mix<1.
            hidden=self.dino(px,output_hidden_states=explain_fixed)
            if self.siglip is not None:
                from waste_siglip import SIG_INPUT, sig_descriptor
                sig=sig_descriptor(self.siglip,SIG_INPUT(image).unsqueeze(0).to(self.device))
            if self.tuned is not None:
                coarse=prefix(self.dino,INFERENCE(image).unsqueeze(0).to(self.device))
            if self.cnn is not None:
                cnn_scores=self.cnn(INFERENCE(image).unsqueeze(0).to(self.device))[0]
        with torch.set_grad_enabled(explain):
            if explain_fixed:
                patches=hidden.hidden_states[-2].detach().requires_grad_(True)
                tokens=self.dino.layernorm(self.dino.encoder.layer[-1](patches))
            else:
                tokens=hidden.last_hidden_state
            features=torch.cat([tokens[:,0],tokens[:,1:].mean(1)],dim=1)
            if self.siglip is not None:
                features=torch.cat((features,sig.expand(len(features),-1)),dim=1)
            dino=self.head(features)
            logits=dino[0] if len(views)==1 else (1-self.crop_weight)*dino[0]+self.crop_weight*dino[1]
            if self.cnn is not None:
                logits=self.weight*logits+(1-self.weight)*cnn_scores
            if self.tuned is not None:
                coarse=coarse.detach().requires_grad_(explain)
                logits=(1-self.mix)*logits+self.mix*self.tuned(coarse)[0]
            if self.material_adapter is not None:
                logits = logits + self.material_adapter(features[:1])[0]
            if self.container_adapter is not None:
                logits = logits + self.container_adapter(features[:1])[0]
            probs=(logits/self.temperature).softmax(0).detach().cpu().numpy()
            preview=image.copy()
            preview.thumbnail((640,480))
            overlay=None
            if explain:
                spatial=coarse if self.tuned is not None else patches
                grad,=torch.autograd.grad(logits[int(probs.argmax())],spatial)
                side=int((spatial.shape[1]-1)**.5)
                heat=(grad[0,1:].mean(0)*spatial[0,1:]).sum(1).relu().reshape(side,side).detach().cpu().numpy()
                if heat.max()>0:
                    mask=Image.fromarray((heat/heat.max()*175).astype(np.uint8)).resize(preview.size,Image.Resampling.BILINEAR)
                    overlay=Image.composite(Image.new('RGB',preview.size,'#ff3615'),preview,mask)
        return probs,preview,overlay
