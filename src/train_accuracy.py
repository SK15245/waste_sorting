"""Target top-1 RealWaste accuracy on the predefined grouped split, then refit for the app."""
import argparse
import csv
import json
import tempfile
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from torch import nn

from accuracy_model import FeatureHead, active_accuracy_checkpoint, mlp
from prepare_accuracy import ROOT, prepare
from train_full_data import calibrate_logits, evaluate
from waste_dino import REVISION, SIZE
from waste_dino import encoder
from refine_accuracy import TunedBlock, collect_tokens, fit_block, predictions


PAIRS={'clean':'crop','dark_noise':'dark_crop','blur':'blur_crop'}
GOAL=.98


def record_net(net):
    return {k:v.detach().cpu().clone() for k,v in net.state_dict().items()}


def make_fit(data, mask, labels):
    x=np.concatenate([data[k][mask] for k in ['clean','crop','aug']]).astype(np.float32)
    y=np.tile(np.searchsorted(labels,data['y'][mask]),3)
    scaler=StandardScaler()
    x=scaler.fit_transform(x)
    info=dict(mean=torch.tensor(scaler.mean_,dtype=torch.float32),scale=torch.tensor(scaler.scale_,dtype=torch.float32),
              classes=len(labels))
    return x,y,info


def head_for(kind,param,x,y,info,dev,validation=None,seed=172):
    cfg=dict(info,kind=kind)
    if kind == 'ensemble':
        # Use separate learners for the joint descriptor and each encoder.
        width = x.shape[1]
        spans = [(0, width), (0, width // 2), (width // 2, width)]
        parts, histories = [], []
        epochs = [param] * len(spans) if isinstance(param, int) else param
        for (start, end), limit, expert_seed in zip(spans, epochs, (172, 379, 613)):
            stats = dict(info, mean=info['mean'][start:end], scale=info['scale'][start:end])
            val = (validation[0][:, start:end], validation[1]) if validation is not None else None
            part, history = head_for('mlp', limit, x[:, start:end], y, stats, dev, val, expert_seed)
            parts.append(part)
            if val is not None:
                histories.append(history)
                print(f'Expert {start}:{end} selected epoch {history["best_epoch"]}', flush=True)
        history = dict(best_epoch=[h['best_epoch'] for h in histories], experts=histories) if histories else None
        return dict(kind=kind, spans=spans, parts=parts), history
    if kind=='logistic':
        model=LogisticRegression(C=param,max_iter=1000).fit(x,y)
        return dict(cfg,weight=torch.tensor(model.coef_,dtype=torch.float32),bias=torch.tensor(model.intercept_,dtype=torch.float32)),None
    inputs=torch.from_numpy(x).to(dev)
    targets=torch.from_numpy(y).to(dev)
    if kind=='rbf':
        # Gaussian kernel ridge, using a reproducible subset of training descriptors as centers.
        idx=np.random.default_rng(27).choice(len(y),min(2048,len(y)),replace=False)
        centers=inputs[idx]
        gamma=param/x.shape[1]
        phi=torch.cat([(-gamma*torch.cdist(batch,centers).square()).exp() for batch in inputs.split(512)])
        expected=nn.functional.one_hot(targets,info['classes']).float()
        mean_x,mean_y=phi.mean(0),expected.mean(0)
        centered=phi-mean_x
        gram=centered.T@centered
        gram.diagonal().add_(.03)
        weight=torch.linalg.solve(gram,centered.T@(expected-mean_y))
        return dict(cfg,centers=centers.cpu(),gamma=gamma,weight=(weight.T*12).cpu(),
                    bias=((mean_y-mean_x@weight)*12).cpu()),None
    torch.manual_seed(seed)
    net=mlp(x.shape[1],info['classes']).to(dev)
    opt=torch.optim.AdamW(net.parameters(),lr=.00055,weight_decay=.025)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=70,eta_min=.000025)
    criterion=nn.CrossEntropyLoss(label_smoothing=.025)
    best_key=(-1.,-1.)
    history=[]
    best_epoch=0
    for epoch in range(1,int(param)+1):
        net.train()
        for batch in torch.randperm(len(targets),device=dev).split(192):
            opt.zero_grad(set_to_none=True)
            loss=criterion(net(inputs[batch]),targets[batch])
            loss.backward()
            opt.step()
        schedule.step()
        if validation is None: continue
        net.eval()
        with torch.no_grad():
            vx,vy=validation
            logits=net(vx)
            accuracy=(logits.argmax(1)==vy).float().mean().item()
            val_loss=nn.functional.cross_entropy(logits,vy).item()
        history.append(dict(epoch=epoch,accuracy=accuracy,cross_entropy=val_loss))
        if (accuracy,-val_loss)>best_key:
            best_key=(accuracy,-val_loss); best_epoch=epoch; best_state=record_net(net)
        if epoch-best_epoch>=12 or accuracy>=GOAL: break
    state=record_net(net) if validation is None else best_state
    return dict(cfg,state=state),dict(best_epoch=best_epoch,history=history)


@torch.inference_mode()
def logits_for(head,data,mask,dev):
    net=FeatureHead(head).to(dev).eval()
    return {view:net(torch.tensor(data[view][mask],device=dev,dtype=torch.float32)).cpu().numpy()
            for view in ('clean','crop','dark_noise','dark_crop','blur','blur_crop')}


def blend(dino,cnn,weight,crop):
    return {v:weight*((1-crop)*dino[v]+crop*dino[cv])+(1-weight)*cnn[v] for v,cv in PAIRS.items()}


def scores(logits,y,domains,labels):
    return {d:{v:evaluate(y[domains==d],labels[a[domains==d].argmax(1)]) for v,a in logits.items()}
            for d in ('RealWaste','TrashNet')}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--siglip',action='store_true',help='Try joint DINOv2 and SigLIP2 representations')
    parser.add_argument('--ensemble',action='store_true',help='Average joint, DINOv2-only and SigLIP2-only neural classifiers')
    args=parser.parse_args()
    if args.ensemble:
        args.siglip=True
    torch.set_num_threads(3)
    dev=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    saved,parent=prepare(ROOT)
    if args.siglip:
        from waste_siglip import prepare_sig
        sigfile=prepare_sig(ROOT,saved)
    with np.load(saved,allow_pickle=False) as cache:
        data={k:cache[k] for k in cache.files}
    if args.siglip:
        mapping={cropped:base for base,cropped in PAIRS.items()}
        with np.load(sigfile,allow_pickle=False) as sig:
            for view in ('clean','crop','aug','dark_noise','dark_crop','blur','blur_crop'):
                data[view]=np.concatenate((data[view],sig[mapping.get(view,view)]),axis=1)
    y,domains,parts,labels=(data[k] for k in ('y','domains','splits','labels'))
    train,val,test=(parts==k for k in ('train','validation','test'))
    v_rw=domains[val]=='RealWaste'
    v_y=y[val]
    cnn={v:data['cnn_'+v][val] for v in PAIRS}
    old_score=float(np.mean(labels[cnn['clean'].argmax(1)][v_rw]==v_y[v_rw]))
    print(f'Incumbent validation top-1: {old_score:.4f} | target {GOAL:.2%}',flush=True)
    out=ROOT/'reports'/'results'/'accuracy_runs'/datetime.now().strftime('%Y%m%d-%H%M%S-%f')
    out.mkdir(parents=True)
    x,targets,info=make_fit(data,train,labels)
    vx=(data['clean'][val][v_rw].astype(np.float32)-info['mean'].numpy())/info['scale'].numpy()
    validation=(torch.tensor(vx,device=dev),torch.tensor(np.searchsorted(labels,v_y[v_rw]),device=dev))
    report=dict(target=GOAL,criterion='Top-1 accuracy on all clean RealWaste validation images',
                parent=parent.relative_to(ROOT).as_posix(),encoder_revision=REVISION,input_size=SIZE,
                incumbent_validation=old_score,baseline_validation=scores(cnn,v_y,domains[val],labels),trials=[])
    incumbent_key=(old_score,float(np.mean([np.mean(labels[a.argmax(1)]==v_y) for a in cnn.values()])))
    best=(-1.,-1.)
    winner=None
    candidates = [('ensemble', [70])] if args.ensemble else [
        ('logistic',[.0003,.003,.03,.3]), ('rbf',[.22,.65,1.4]), ('mlp',[70])]
    report.update(include_siglip=args.siglip, ensemble=args.ensemble)
    for kind,params in candidates:
        for param in params:
            head,history=head_for(kind,param,x,targets,info,dev,validation)
            pred=logits_for(head,data,val,dev)
            local_best=(-1.,-1.)
            for weight in [.35,.55,.75,.9,1.]:
                for crop in [0.,.35,.6]:
                    logits=blend(pred,cnn,weight,crop)
                    acc=float(np.mean(labels[logits['clean'][v_rw].argmax(1)]==v_y[v_rw]))
                    robust=np.mean([np.mean(labels[s.argmax(1)]==v_y) for s in logits.values()])
                    key=(acc,float(robust))
                    local_best=max(local_best,key)
                    if key>best:
                        best=key; best_head=head; best_logits=logits
                        winner=dict(kind=kind,param=(history['best_epoch'] if history else param),
                                    dino_weight=weight,crop_weight=crop)
            trial=dict(kind=kind,param=param,best_accuracy=local_best[0])
            if history: trial.update(history)
            report['trials'].append(trial)
            print(f'{kind} {param}: best validation accuracy {local_best[0]:.4f}',flush=True)
        if best[0]>=GOAL: break
    if not winner:
        report['selected']='incumbent'
        (out/'metrics.json').write_text(json.dumps(report,indent=2))
        print('Current model retained.',flush=True)
        return
    tuned=None
    if best[0]<GOAL and not args.siglip:
        tmp=tempfile.TemporaryDirectory(dir=ROOT/'.cache',ignore_cleanup_errors=True)
        pretrained=encoder(ROOT,dev)
        tokens,held=collect_tokens(ROOT,pretrained,dev,Path(tmp.name))
        trial=fit_block(pretrained,tokens,held,y,train,labels,dev,35,(val,best_logits,domains[val]))
        report['fine_tune_history']=trial['history']
        if trial['key']>best:
            tuned=trial
            best=tuned['key'];best_logits=tuned['logits']
            winner.update(tuned_epochs=tuned['epoch'],tuned_mix=tuned['mix'])
    current=active_accuracy_checkpoint(ROOT/'reports'/'results')
    if current is not None:
        deployed_report=json.loads((current.parent/'metrics.json').read_text(encoding='utf-8'))
        incumbent_key=max(incumbent_key,(deployed_report['validation']['RealWaste']['clean']['accuracy'],1.))
    if best<=incumbent_key:
        report.update(selected='incumbent',best_trial=winner,best_candidate_accuracy=best[0])
        (out/'metrics.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
        print(f'Incumbent validation {incumbent_key[0]:.4f} retained; candidate {best[0]:.4f}. Run: {out}',flush=True)
        return
    report.update(selected=winner,validation=scores(best_logits,v_y,domains[val],labels))
    clean_pred=labels[best_logits['clean'][v_rw].argmax(1)]
    mistakes=Counter((actual,predicted) for actual,predicted in zip(v_y[v_rw],clean_pred) if actual!=predicted)
    report['validation_error_pairs']=[dict(actual=a,predicted=p,count=n) for (a,p),n in mistakes.most_common()]
    temp,threshold=calibrate_logits(np.concatenate(list(best_logits.values())),np.tile(v_y,len(PAIRS)),labels)
    new=logits_for(best_head,data,test,dev)
    cnn_test={v:data['cnn_'+v][test] for v in PAIRS}
    final_logits=blend(new,cnn_test,winner['dino_weight'],winner['crop_weight'])
    if tuned is not None:
        block=TunedBlock(pretrained,len(labels)).to(dev)
        block.load_state_dict(tuned['state'])
        logits=predictions(block,tokens,held,test,dev)
        final_logits={v:tuned['mix']*logits[v]+(1-tuned['mix'])*a for v,a in final_logits.items()}
    report['benchmark']=scores(final_logits,y[test],domains[test],labels)
    report['incumbent_benchmark']=scores(cnn_test,y[test],domains[test],labels)
    clean_rw=domains[test]=='RealWaste'
    true=y[test][clean_rw]; predicted=labels[final_logits['clean'][clean_rw].argmax(1)]
    report.update(clean_test_correct=int((true==predicted).sum()),clean_test_total=len(true),
                  goal_reached_on_test=bool((true==predicted).mean()>=GOAL),temperature=temp,threshold=threshold)
    # Save per-image predictions for auditing the held-out split. No test prediction selects a configuration.
    with (ROOT/'data'/'manifest.csv').open(encoding='utf-8-sig') as f:
        rows=list(csv.DictReader(f))
    with (out/'test_predictions.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.writer(f); writer.writerow(['dataset','path','true',*PAIRS])
        for j,i in enumerate(np.flatnonzero(test)):
            writer.writerow([domains[i],rows[i]['path'],y[i],*[labels[a[j].argmax()] for a in final_logits.values()]])
    def save(name,head,cnn_file,count,extra=None):
        ckpt=dict(head=head,labels=labels.tolist(),temperature=temp,threshold=threshold,
                  dino_weight=winner['dino_weight'],crop_weight=winner['crop_weight'],
                  cnn_path=(parent/cnn_file).relative_to(ROOT).as_posix(),training_images=int(count),
                  encoder_revision=REVISION,model_type='dino_fusion')
        ckpt['include_siglip']=args.siglip
        if extra is not None:
            ckpt.update(tuned_state=extra,tuned_mix=tuned['mix'])
        torch.save(ckpt,out/name)
    save('evaluation_model.pt',best_head,'evaluation_model.pt',train.sum(),tuned['state'] if tuned else None)
    print('Selected',winner,'| validation',round(best[0],4),'| test',report['clean_test_correct'],'/',len(true),flush=True)
    del x,targets
    x,targets,info=make_fit(data,np.ones(len(parts),dtype=bool),labels)
    full,_=head_for(winner['kind'],winner['param'],x,targets,info,dev)
    all_state=None
    if tuned is not None:
        all_state=fit_block(pretrained,tokens,held,y,np.ones(len(parts),dtype=bool),labels,dev,tuned['epoch'])
    if 'tmp' in locals():
        del tokens
        tmp.cleanup()
    save('deployed.pt',full,'deployed.pt',len(parts),all_state)
    report['final_fit_originals']=len(parts)
    report['include_siglip']=args.siglip
    (out/'metrics.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    previous=active_accuracy_checkpoint(ROOT/'reports'/'results')
    previous_acc=old_score
    if previous is not None:
        previous_report=json.loads((previous.parent/'metrics.json').read_text(encoding='utf-8'))
        previous_acc=previous_report['validation']['RealWaste']['clean']['accuracy']
    if best[0]>previous_acc:
        with tempfile.NamedTemporaryFile('w',dir=out.parent,delete=False,encoding='utf-8') as ptr:
            ptr.write(out.name)
        Path(ptr.name).replace(out.parent/'active_run.txt')
    print('Completed:',out,flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=3): main()
