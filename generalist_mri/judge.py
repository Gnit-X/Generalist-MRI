"""A bounded case-local controller. Receipts and the offline evaluator live in distinct processes."""
import json,hashlib,time
from pathlib import Path
from PIL import Image,ImageDraw
import numpy as np,nibabel as nib
from .forkflow import Flow,read
from .tools import function
from .common import safe_file,sha256
from .lifecycle import atomic_copy

ACTIONS=['OBSERVE','MEASURE','ALGORITHM_CHANGE','REVISE','USE_REFERENCE','STOP']
S={'type':'string'};I={'type':'integer'};SEQ={'type':'array','items':S};INTS={'type':'array','items':I}
VIEW={'type':'object','properties':{'images':SEQ,'plane':{'type':'string','enum':['axial','coronal','sagittal']},'slices':INTS,'roi':{'type':'array','items':INTS},'overlay':{'type':'boolean'}},'required':['images','plane','slices'],'additionalProperties':False}
PROPS={'unresolved_issue':S,'supporting_evidence':S,'evidence_ids':SEQ,'selected_action':{'type':'string','enum':ACTIONS},'expected_benefit':S,
       'estimated_cost':{'type':'object','properties':{'tokens':I,'seconds':I},'required':['tokens','seconds'],'additionalProperties':False},
       'stop_condition':S,'previous_verdict':{'type':'string','enum':['none','accept','reject']},'verification':S,
       'submit_hash':S,'view':VIEW,'code':S,'method':S,'reference':{'type':'string','enum':['intensity_distribution','connected_regions']}}
TOOL=function('case_decision','Make an auditable public action selection and execute it. Cite IDs from the monitor. One intervention per call.',PROPS,['unresolved_issue','supporting_evidence','evidence_ids','selected_action','expected_benefit','estimated_cost','stop_condition','previous_verdict'])
CARDS={'intensity_distribution':'Current-case recipe: choose foreground and background from the current image, inspect their finite intensity distributions and quantify overlap. Choose any cutoffs independently. No supplied thresholds or coordinates.',
'connected_regions':'Current-case recipe: grow within a caller-defined eligibility mask from an observed seed using scipy.ndimage.binary_propagation, then measure connected components. Choose connectivity and any filtering rules for this case.'}
GUIDE="""The initial result is safely stored. Use only case_decision. Public fields are short operational observations, not private reasoning. Cite monitor IDs and the specific visual or numerical finding. Without a concrete actionable problem you may STOP immediately. A confidence number alone is insufficient. Cost is estimated incremental tokens (including the next review request) and seconds. OBSERVE needs a targeted view. MEASURE needs code printing a purposeful measurement. REVISE or ALGORITHM_CHANGE needs free Python writing exactly the monitor's new_output under /workspace; also specify the targeted evidence view, method and expected improvement. Do not overwrite existing files. A mask revision returns its exact overlay in this transaction; a scalar revision returns source pixels annotated with the score. After seeing those pixels use previous_verdict accept or reject, cite the exact new image ID and give verification explaining what is visible. STOP defaults to the most recent accepted candidate; submit_hash may select an earlier legal candidate. USE_REFERENCE may retrieve one approved generic computation recipe, never another patient's image or labels. At most two interventions. STOP is always local once decided."""
class InterventionError(RuntimeError): pass
class JudgeFlow(Flow):
    def start(self,history):
        mode=self.mode;self.mode='Direct'
        try:state=super().start(history)
        finally:self.mode=mode
        self.rounds=0;self.proposal=None;self.recent=[];self.workcalls=0;self.refs={};self.base_count=0
        es=[json.loads(l) for l in (self.parent/'control/events.jsonl').open()]
        for e in es:
            k,v=e['kind'],e['payload']
            if k=='tool_call':
                try:a=json.loads(v['arguments'])
                except ValueError:continue
                if v['name']=='execute_python':self.last_program=(hashlib.sha256(a.get('code','').encode()).hexdigest(),a.get('rationale'),a.get('observation'))
                if v['name'] in ('render_overlay','render_slices'):self.last_view={key:a.get(key) for key in ('images','plane','slices','roi','mask')}
            if k=='tool_return' and v.get('name')=='execute_python' and v.get('reply',{}).get('result',{}).get('exit_code')==0 and getattr(self,'last_program',None):
                h,m,o=self.last_program;self.refs['exec:'+h[:12]]=dict(method=m,observation=o)
            if k=='images_delivered':
                for im in v['images']:
                    h=im.get('png_sha256','')
                    if h in self.images:self.refs['img:'+h[:12]]=dict(kind=im['kind'],images=im.get('images'),file=im.get('path'),view=getattr(self,'last_view',None),mask=im.get('mask_sha256'))
        h=self.saved[-1]['candidate_sha256'];self.refs['candidate:'+h[:12]]=self.saved[-1]['arguments']
        self.base_count=len(self.refs)
        history.append({'role':'user','content':GUIDE+(' Static protocol: first OBSERVE a genuinely different view, then STOP or revise once and verify.' if mode=='Static' else ' Judge protocol: choose adaptively; change algorithms if the evidence warrants it.')})
        return state
    def tools(self,tools):return [TOOL]
    def allowed(self):
        if self.rounds>=2:return ['STOP']
        if self.mode=='Static':return ['OBSERVE'] if self.rounds==0 else ['REVISE','ALGORITHM_CHANGE','STOP']
        return ACTIONS
    def monitor(self,pending,provider,lim,remaining):
        pending_ids=['img:'+p['png_sha256'][:12] for p in pending if p.get('png_sha256')]
        legal=[s['candidate_sha256'] for s in self.saved]
        return dict(allowed=self.allowed(),interventions=self.rounds,remaining_seconds=int(remaining),remaining_tokens=lim.max_total_tokens-provider.tokens,remaining_requests=lim.max_api_requests-provider.calls,legal=legal,
            citations=self.refs,pixels_in_this_request=pending_ids,prior_actions=self.recent,new_output=f'v3_candidate_{self.rounds+1:02d}'+self.ext,
            initial_observation=self.saved[0]['arguments'],latest_candidate_summary=self.saved[-1].get('summary'),pending_verification=self.proposal,available_reference_cards=list(CARDS))
    def receipts(self,pending,seen_inputs):
        for im in pending:
            h=im.get('png_sha256')
            if h:
                self.images.add(h);self.refs['img:'+h[:12]]={k:im.get(k) for k in ('kind','path','images','view','mask_sha256','candidate_sha256')}
                if im.get('mask_sha256'):self.mask_images.add(im['mask_sha256'])
    def check(self,name,args):
        if name!='case_decision':raise InterventionError('undeclared action')
    def cite(self,a):
        ids=a['evidence_ids']
        if not isinstance(ids,list) or not ids or any(i not in self.refs for i in ids):raise InterventionError('missing or unknown evidence ID')
        for k in ('unresolved_issue','supporting_evidence','expected_benefit','stop_condition'):
            if not isinstance(a[k],str) or not a[k].strip():raise InterventionError('empty public field '+k)
        if a['selected_action']!='STOP' and (a['unresolved_issue'].strip().lower() in ('none','no issue','n/a') or not any(x.startswith(('img:','exec:')) for x in ids)):raise InterventionError('intervention requires concrete evidence')
    def settle(self,a):
        if not self.proposal:
            if a['previous_verdict']!='none':raise InterventionError('no pending candidate')
            return
        pr=self.proposal;key='img:'+pr['png'][:12]
        if a['previous_verdict'] not in ('accept','reject') or key not in a['evidence_ids'] or not a.get('verification','').strip() or key not in self.refs:raise InterventionError('new candidate requires review of exact attached pixels')
        if a['previous_verdict']=='accept':
            rec,p=self.staged[pr['sha']];rec['authorized_by']='model_verified_exact_overlay';rec['summary']=pr['summary']
            rec['arguments']['observation']=a['verification']
            self.preserve(rec,p,'accepted_exact_overlay');self.refs['candidate:'+pr['sha'][:12]]=pr['summary']
        self.audit.event('judge_verdict',dict(sha=pr['sha'],png=pr['png'],verdict=a['previous_verdict'],observation=a['verification']));self.proposal=None
    def execute(self,a,backend,queue,provider,lim,started,usage,result):
        action=a.get('selected_action');self.audit.event('judge_decision',a)
        self.cite(a);self.settle(a)
        if action not in self.allowed():raise InterventionError('action forbidden in this phase')
        cost=a['estimated_cost']
        if not all(type(cost.get(k))==int and cost[k]>=0 for k in ('tokens','seconds')):raise InterventionError('invalid cost estimate')
        if action=='STOP':
            h=a.get('submit_hash') or self.saved[-1]['candidate_sha256']
            if h not in {s['candidate_sha256'] for s in self.saved}:raise InterventionError('illegal candidate selected')
            if h!=self.saved[-1]['candidate_sha256']:
                prev=next(s for s in self.saved if s['candidate_sha256']==h);self.preserve(prev,self.root/prev['candidate'],'selected earlier legal version')
            self.commit(result,'judge_stop' if self.mode=='Judge' else 'static_stop');return None,None
        after=lim.max_wall_seconds-(time.monotonic()-started)
        reserve_tokens=max(int(usage.get('input_tokens',0))+16384+lim.max_output_tokens,cost['tokens'])
        if provider.calls>=lim.max_api_requests or lim.max_total_tokens-provider.tokens<reserve_tokens or after<max(40,cost['seconds']+15):
            self.audit.event('reserve_declined',dict(action=action,required_tokens=reserve_tokens,remaining_seconds=after));self.commit(result,'budget_reserve');return None,None
        self.rounds+=1;nr=self.rounds;output=f'v3_candidate_{nr:02d}'+self.ext
        ws=self.root/'workspace';inputs=self.root/'inputs'
        def invoke(n,args):
            left=lim.max_wall_seconds-(time.monotonic()-started)-15
            if left<1 or self.workcalls>=lim.max_tool_calls:raise InterventionError('worker reserve exhausted')
            self.workcalls+=1
            r=backend.invoke(n,args,inputs,ws,timeout=min(lim.tool_timeout_seconds,left))
            self.audit.event('executor_return',dict(round=nr,tool=n,args=args,reply=r))
            if not r.get('ok') or (n=='execute_python' and r.get('result',{}).get('exit_code')!=0):raise InterventionError('executor failed: '+n)
            return r
        info={'action':action,'round':nr};image=None
        if action=='USE_REFERENCE':
            if a.get('reference') not in CARDS:raise InterventionError('reference not allowlisted')
            info['reference']=CARDS[a['reference']];self.refs['ref:'+a['reference']]=info['reference']
        if action in ('MEASURE','REVISE','ALGORITHM_CHANGE'):
            code=a.get('code','')
            if not code.strip():raise InterventionError('code required')
            method=a.get('method') or a['expected_benefit']
            if (ws/output).exists():raise InterventionError('reserved output already exists')
            fn=f'v3_exec_{nr:02d}.py';safe_file(ws,fn,must_exist=False);(self.root/'control'/fn).write_text(code);(ws/fn).write_text(code)
            ret=invoke('execute_python',{'code_path':fn});info['stdout']=ret.get('stdout','')[:2500]
            h=sha256(self.root/'control'/fn);self.refs['exec:'+h[:12]]=dict(method=method,stdout=info['stdout'])
            if action=='MEASURE' and (ws/output).exists():raise InterventionError('measurement wrote a designated prediction')
        revision=action in ('REVISE','ALGORITHM_CHANGE')
        if revision:
            self.stage(output,dict(observation=a['supporting_evidence'],rationale=a['expected_benefit']))
            h=sha256(safe_file(ws,output));rec,p=self.staged[h]
            if self.scalar:
                val=read(p);score=val[self.task['score_field']]
                summary=dict(score=score,prediction=val['prediction'],prior_score=read(self.root/self.saved[-1]['candidate'])[self.task['score_field']])
            else:
                cur=np.asanyarray(nib.load(p).dataobj);old=np.asanyarray(nib.load(self.root/self.saved[-1]['candidate']).dataobj);vals,counts=np.unique(cur,return_counts=True)
                summary=dict(label_voxels=dict(zip(map(str,vals),map(int,counts))),changed_voxels=int(np.count_nonzero(cur!=old)))
            info.update(candidate=h,summary=summary)
        if action=='OBSERVE' or revision:
            v=a.get('view') or {};images=v.get('images',[]);slices=v.get('slices',[])
            if not images or any(i not in self.paths for i in images) or not 1<=len(slices)<=16 or not all(type(j)==int for j in slices):raise InterventionError('explicit current-case images and target slices required')
            if v.get('plane') not in ('axial','sagittal','coronal'):raise InterventionError('unknown plane')
            file=f'v3_view_{nr:02d}.png';safe_file(ws,file,must_exist=False);args=dict(images=images,slices=slices,plane=v['plane'],output=file)
            if v.get('roi'):args['roi']=v['roi']
            overlay=(revision or v.get('overlay',False))
            if overlay and not self.scalar:
                mask=self.staged[h][1] if revision else self.root/self.saved[-1]['candidate']
                display=f'v3_display_{nr:02d}.nii.gz';atomic_copy(mask,ws/display);args['mask']=display
                invoke('render_overlay',args)
            else:invoke('render_slices',args)
            path=safe_file(ws,file)
            if overlay and self.scalar:
                pred=read(self.staged[h][1] if revision else self.root/self.saved[-1]['candidate'])
                with Image.open(path) as im:
                    board=Image.new('RGB',(max(im.width,420),im.height+28));board.paste(im.convert('RGB'),(0,28))
                    ImageDraw.Draw(board).text((6,6),f"Candidate {pred['prediction']} | {self.task['score_field']} = {pred[self.task['score_field']]} | {(h if revision else self.saved[-1]['candidate_sha256'])[:12]}",fill='white')
                    path=safe_file(ws,f'v3_scalar_{nr:02d}.png',must_exist=False);board.save(path)
            png=sha256(path)
            if self.mode=='Static' and action=='OBSERVE' and png in self.images:raise InterventionError('duplicate fixed verification view')
            record=dict(kind=('scalar_overlay' if self.scalar else 'overlay') if overlay else 'input',png_sha256=png,path=path.name,images=images,view=v)
            if overlay:
                record['candidate_sha256']=h if revision else self.saved[-1]['candidate_sha256']
                if not self.scalar:record['mask_sha256']=record['candidate_sha256']
            image=queue(path,record);info['image_receipt']='img:'+png[:12]
            if revision:self.proposal=dict(sha=h,png=png,summary=summary)
        self.recent.append(dict(action=action,issue=a['unresolved_issue'],benefit=a['expected_benefit'],result=info))
        self.audit.event('intervention_complete',info)
        return {'ok':True,'result':info},image

class ScalarSeed(Flow):
    """Return the declared class and score on actual previously delivered MRI pixels."""
    needs_scalar_receipt=True
    def receipts(self,pending,seen_inputs):
        super().receipts(pending,set())
        for im in pending:
            if im.get('kind')=='input' and im.get('png_sha256'):
                self.source_receipt=im
            if im.get('kind')=='scalar_overlay' and seen_inputs:
                h=im['candidate_sha256']
                if h not in self.staged:raise ValueError('overlay is not bound to the initial score')
                self.images.add(im['png_sha256'])
                rec,path=self.staged[h]
                if not self.saved:self.preserve(rec,path,'authorized score and delivered annotated source pixels')
    def annotate(self,queue):
        if len(self.staged)!=1:raise ValueError('expected one scalar proposal')
        h,(rec,path)=next(iter(self.staged.items()));im=getattr(self,'source_receipt',None)
        if not im:raise ValueError('no source pixel receipt')
        src=safe_file(self.root/'workspace',im['path'])
        if sha256(src)!=im['png_sha256']:raise ValueError('source pixels changed')
        data=read(path);dst=safe_file(self.root/'workspace','initial_score_'+h[:16]+'.png',must_exist=False)
        with Image.open(src) as pic:
            canvas=Image.new('RGB',(max(420,pic.width),pic.height+28));canvas.paste(pic.convert('RGB'),(0,28))
            ImageDraw.Draw(canvas).text((6,6),f"{data['prediction']} | {self.task['score_field']}={data[self.task['score_field']]} | {h[:12]}",fill='white')
            canvas.save(dst)
        record=dict(kind='scalar_overlay',path=dst.name,images=im['images'],source_png=im['png_sha256'],png_sha256=sha256(dst),candidate_sha256=h)
        self.audit.event('scalar_seed_overlay',record)
        return queue(dst,record)
