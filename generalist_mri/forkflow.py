"""Controller-side paired continuations. Only immutable, authorized candidates can be delivered."""
import copy,json,hashlib
from pathlib import Path
from .common import safe_file, sha256, verify_seal, write_json
from .lifecycle import atomic_copy,commit_submission
from .imaging import validate_mask
from .classification import read_prediction
from .tools import function
def read(p):return json.loads(Path(p).read_text())
def digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':')).encode()).hexdigest()

DECIDE=function('review_result','After looking at evidence, accept the saved candidate, or request a correction with a specific public reason.',{'decision':{'type':'string','enum':['accept','correct']},'basis':{'type':'string'}},['decision','basis'])
SEED_PROMPT = """Establish a common initial usable prediction for a paired research experiment. Observe and compute freely. Save your FIRST usable output as initial.nii.gz (segmentation) or initial.json (classification). Intermediate files may have other names. On the Python call creating the candidate provide reserve_output with its path, your actual visual observation, and your rationale. This explicitly authorizes the controller to preserve and submit these exact bytes as a valid fallback once validated. For a mask render an overlay of that exact file immediately; the model must receive it. No further optimization of this initial candidate. If automatic reservation is unavailable use finish on the first usable result. A genuine failure can be reported."""


def read_fork(parent):
    """Load a sealed Seed checkpoint and its bound candidate and workspace."""
    try:
        safe_file(parent, 'seal.json')
    except ValueError as exc:
        raise ValueError('Parent run must contain a regular seal.json') from exc
    files = verify_seal(parent)['files']
    required = {'control/fork.json', 'control/fork_history.json', 'control/escrow/current.json',
                'control/events.jsonl', 'control/result.json'}
    if not required.issubset(files):
        raise ValueError('Parent run lacks a sealed Seed checkpoint')
    pack = read(parent/'control/fork.json')
    history = read(parent/'control/fork_history.json')
    candidate = read(parent/'control/escrow/current.json')
    seed_result = read(parent/'control/result.json')
    if seed_result.get('status') not in ('completed', 'export_pending'):
        raise ValueError('The Seed run did not deliver a valid candidate')
    prefix = 'snapshots/fork_workspace/'
    workspace = {name[len(prefix):]: value for name,value in files.items() if name.startswith(prefix)}
    if digest(history) != pack['history_hash'] or digest(workspace) != pack['workspace_hash']:
        raise ValueError('Seed history or workspace hash mismatch')
    if (candidate['candidate'] not in files
            or not (files[candidate['candidate']] == candidate['candidate_sha256'] == pack['candidate_hash'])):
        raise ValueError('Seed candidate hash mismatch')
    return pack, history, candidate, workspace, seed_result


class Flow:
    def __init__(self,mode,root,task,paths,audit,parent=None):
        self.mode,self.root,self.task,self.paths,self.audit=mode,root,task,paths,audit
        self.parent=Path(parent) if parent else None
        self.scalar=task.get('output')=='classification'
        self.ext='.json' if self.scalar else '.nii.gz'
        self.initial='initial'+self.ext
        self.inputs={k:sha256(v) for k,v in paths.items()}
        self.contract=digest(task)
        self.images=set();self.mask_images=set()
        self.staged={};self.saved=[];self.ready=False
        self.seed_result=None
        self.root.joinpath('control/escrow').mkdir(exist_ok=True)
    def validate(self,path):
        if self.scalar:
            val,info=read_prediction(path,self.task)
            if not info['analysis_succeeded']:raise ValueError('candidate is an abstention')
            return info
        v=validate_mask(path,self.paths[self.task['reference']],self.task['labels'],self.task['dtype'])
        if not v['valid']:raise ValueError('invalid mask geometry or labels')
        return v
    def start(self,history):
        state=(set(),set(),0)
        if self.parent:
            pack, saved_history, data, workspace, self.seed_result = read_fork(self.parent)
            if pack['contract']!=self.contract or pack['inputs']!=self.inputs:raise ValueError('cross-case fork')
            history[:]=saved_history
            self.images=set(pack['images']);self.mask_images=set(pack['seen_masks'])
            if data['contract']!=self.contract or data['inputs']!=self.inputs:raise ValueError('Seed candidate binding mismatch')
            for relative in workspace:
                archived = safe_file(self.parent/'snapshots/fork_workspace', relative)
                atomic_copy(archived, self.root/'workspace'/relative, overwrite=True)
            self.preserve(data,safe_file(self.parent,data['candidate']),'inherited')
            state=(set(pack['seen_inputs']),set(pack['seen_masks']),pack['generated_calls'])
            self.audit.event('paired_origin',pack)
            history.append({'role':'user','content':'Shared case checkpoint. The shared initial construction policy is complete; apply the new continuation policy that follows. '+json.dumps({'path':data['arguments'].get('mask',data['arguments'].get('prediction')),'sha256':data['candidate_sha256'],'public_assessment':data['arguments'],'images':sorted(self.images)})})
        self.ready=True
        if self.mode=='Seed':history.append({'role':'user','content':SEED_PROMPT})
        return state
    def tools(self,tools):
        out=copy.deepcopy(tools)
        for t in out:
            if t['name']=='execute_python':
                t['parameters']['properties']['reserve_output']={'type':'string','description':'Explicit prior authority to save this output as fallback after successful execution, actual required pixel delivery, and structural validation. Include observation and rationale.'}
        return out+[DECIDE]
    def check(self,name,args):
        if self.mode=='Seed' and not self.saved and self.staged and name=='execute_python':
            raise ValueError('first valid candidate frozen; view its exact overlay or finish')
    def preserve(self,record,src,why):
        h=record['candidate_sha256'];dest=self.root/'snapshots/escrow'/(h+self.ext)
        if sha256(src)!=h:raise ValueError('candidate bytes changed')
        if not dest.exists():atomic_copy(src,dest)
        if sha256(dest)!=h:raise ValueError('escrow integrity failure')
        value=dict(record,candidate=str(dest.relative_to(self.root)),contract=self.contract,inputs=self.inputs)
        self.validate(dest)
        seq=len(self.saved)+1
        write_json(self.root/'control/escrow'/f'{seq:04d}.json',value)
        write_json(self.root/'control/escrow/current.json',value)
        self.saved.append(value)
        self.audit.event('escrow_eligible',{'sha256':h,'sequence':seq,'reason':why})
    def stage(self,path,args):
        if not args.get('observation') or not args.get('rationale'):raise ValueError('public visual observation and rationale required for fallback')
        f=safe_file(self.root/'workspace',path);validation=self.validate(f);h=sha256(f)
        if self.mode=='Seed' and self.staged and h not in self.staged:raise ValueError('first eligible draft is immutable')
        staged=self.root/'snapshots/provisional'/(h+self.ext)
        if not staged.exists():atomic_copy(f,staged)
        record={'candidate_sha256':h,'arguments':{'prediction' if self.scalar else 'mask':path,'observation':args['observation'],'rationale':args['rationale']},'validation':validation,'authorized_by':'explicit_model_reserve_output','version':2}
        if self.scalar:record['output']='classification'
        self.staged[h]=(record,staged)
        self.audit.event('provisional',{'sha256':h,'path':path})
    def receipts(self,pending,seen_inputs):
        for im in pending:
            if im.get('kind') in ('input','overlay') and im.get('png_sha256'):
                self.images.add(im['png_sha256'])
                if im.get('mask_sha256'):self.mask_images.add(im['mask_sha256'])
        for h,(rec,p) in list(self.staged.items()):
            if seen_inputs and (self.scalar or h in self.mask_images) and not any(s['candidate_sha256']==h for s in self.saved):
                self.preserve(rec,p,'authorized execution and delivered pixels')
    def after(self,name,args,reply,seen_inputs):
        if name=='execute_python' and reply.get('ok') and reply.get('result',{}).get('exit_code')==0:
            path=args.get('reserve_output')
            if path:
                if self.mode=='Seed' and path.removeprefix('/workspace/')!=self.initial:raise ValueError('use named first output '+self.initial)
                self.stage(path,args);self.receipts([],seen_inputs)
    def review(self,args):
        if not self.saved or not args.get('basis'):raise ValueError('eligible saved candidate and public reason required')
        self.audit.event('review_result',args)
        if args['decision']=='accept':return True
        if args['decision']!='correct':raise ValueError('unknown decision')
        return False
    def freeze(self,history,seen_inputs,seen_masks,generated_calls):
        dest=self.root/'snapshots/fork_workspace';dest.mkdir(exist_ok=True)
        for f in (self.root/'workspace').rglob('*'):
            if f.is_file():
                rel=f.relative_to(self.root/'workspace')
                atomic_copy(safe_file(self.root/'workspace',str(rel)),dest/rel)
        write_json(self.root/'control/fork_history.json',history)
        pack=dict(contract=self.contract,inputs=self.inputs,history_hash=digest(history),candidate_hash=self.saved[-1]['candidate_sha256'],seen_inputs=sorted(seen_inputs),seen_masks=sorted(seen_masks),generated_calls=generated_calls,images=sorted(self.images),workspace_hash=digest({str(f.relative_to(dest)):sha256(f) for f in dest.rglob('*') if f.is_file()}))
        write_json(self.root/'control/fork.json',pack)
    def commit(self,result,reason):
        value=read(self.root/'control/escrow/current.json');src=self.root/value['candidate']
        if value['contract']!=self.contract or value['inputs']!=self.inputs or sha256(src)!=value['candidate_sha256']:raise ValueError('escrow binding mismatch')
        self.validate(src);write_json(self.root/'control/submission.json',value)
        p=commit_submission(self.root,value)
        result.update(status='completed',final=str(p),final_sha256=sha256(p),delivery=reason)
        self.audit.event('escrow_commit',{'sha256':sha256(p),'authorized_by':value['authorized_by'],'reason':reason})
