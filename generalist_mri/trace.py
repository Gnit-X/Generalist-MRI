"""Public, event-derived research records. Never infer or decrypt hidden reasoning."""
import json
import os
from pathlib import Path
import shutil
import time
from .common import safe_file, sha256, write_json, timestamp
from .provider import loggable


FIELDS = ('reasoning_summary observation_summary decision_summary tool_name tool_arguments '
          'generated_code execution_result viewed_images candidate_mask revision_summary error '
          'input_tokens output_tokens reasoning_tokens cached_tokens elapsed_time').split()


def parsed_arguments(call):
    """Keep public JSON verbatim; only objects can supply optional annotations."""
    try:
        value=json.loads(call.get('arguments','{}'))
    except (ValueError,TypeError):
        return None, {}
    return value, value if isinstance(value,dict) else {}


class ResearchTrace:
    def __init__(self, root, audit, started):
        self.root=Path(root); self.audit=audit; self.started=started
        self.response_id=None; self.summary=None; self.call=None; self.code=None
        self.delivered=[]; self.candidates=[]; self.known=set(); self.response_status=[]
        self.usage=[]; self.task=None; self.last_step=None
        for name in ('scripts','views','intermediate_masks'): (self.root/name).mkdir()
        for name in ('trace.jsonl','reasoning_summary.jsonl'): (self.root/name).touch()
        (self.root/'task_prompt.txt').touch()
        write_json(self.root/'context_audit.json',{'memory_free':True,'status':'not_initialized_no_model_context'})

    def append(self,name,record):
        with (self.root/name).open('a',encoding='utf-8') as f:
            f.write(json.dumps(self.audit.redact(record),ensure_ascii=False,allow_nan=False)+'\n')
            f.flush(); os.fsync(f.fileno())

    def context(self,history,task,resume_from=None):
        self.task=task
        (self.root/'task_prompt.txt').write_text(self.audit.redact(task['prompt']),encoding='utf-8')
        write_json(self.root/'context_audit.json',self.audit.redact({
            'memory_free':True,'scope':'independent_case' if not resume_from else 'explicit_same_case_continuation',
            'run_id':self.root.name,'store':False,'previous_response_id':None,'conversation_id':None,
            'initial_context':loggable(history),'initial_context_sha256':__import__('hashlib').sha256(json.dumps(history,sort_keys=True).encode()).hexdigest(),
            'sources':['current_task_prompt','current_task_labels','current_case_input_metadata','generic_tool_instructions']+
                      (['sealed_same_case_artifacts'] if resume_from else []),
            'same_case_parent':str(resume_from) if resume_from else None,
            'input_hashes':{k:v['sha256'] for k,v in task['inputs'].items()},
            'chatgpt_memory_imported':False,'codex_history_imported':False,'project_reports_imported':False,
            'rag_enabled':False,'web_search_enabled':False,'gt_available_to_agent':False,
            'application_cross_case_cache':False,
            'retention_note':'store=False is not a claim of server-side Zero Data Retention. Provider prompt caching is not application case memory.'}))

    def event(self,event):
        kind=event['kind']; p=event['payload']; self.last_step=event['sequence']
        row=dict.fromkeys(FIELDS)
        row.update(step_id=event['sequence'],response_id=self.response_id,timestamp=event['time'],
                   event_type=kind,information_class='D',elapsed_time=time.monotonic()-self.started,
                   controller_summary=kind)
        if kind == 'api_response' and self.task and self.task.get('output') == 'classification':
            write_json(self.root/'control/raw_responses'/f'response-{len(self.usage)+1:03d}.json',p)
        if kind in ('api_response','mock_response'):
            self.response_id=p.get('id'); row['response_id']=self.response_id
            summaries=[]
            for item in p.get('output',[]):
                if item.get('type')=='reasoning':
                    for s in item.get('summary') or []:
                        if s.get('type')=='summary_text' and isinstance(s.get('text'),str) and s['text']:
                            summaries.append(s['text'])
                            self.append('reasoning_summary.jsonl',dict(step_id=event['sequence'],response_id=self.response_id,
                                timestamp=event['time'],reasoning_item_id=item.get('id'),information_class='A',text=s['text']))
            self.summary=summaries or None
            row.update(reasoning_summary=self.summary,information_class='A' if summaries else 'D',
                       reasoning_summary_status='returned' if summaries else 'not_returned')
            public=[c['text'] for item in p.get('output',[]) if item.get('type')=='message'
                    for c in item.get('content',[]) if c.get('type')=='output_text']
            row['model_public_text']=public or None  # B, never labelled native reasoning.
            row['model_public_text_class']='B' if public else None
            u=p.get('usage') or {}
            row.update(input_tokens=u.get('input_tokens'),output_tokens=u.get('output_tokens'),
                       reasoning_tokens=(u.get('output_tokens_details') or {}).get('reasoning_tokens'),
                       cached_tokens=(u.get('input_tokens_details') or {}).get('cached_tokens'))
            self.usage.append({'response_id':self.response_id,**u})
            self.response_status.append({'response_id':self.response_id,'status':row['reasoning_summary_status']})
        elif kind=='tool_call':
            self.call=p
            raw,args=parsed_arguments(p)
            row.update(information_class='C',tool_name=p.get('name'),tool_arguments=raw,
                       tool_arguments_raw=p.get('arguments'),
                       reasoning_summary=self.summary,decision_summary=args.get('rationale'),
                       observation_summary=args.get('observation'),revision_summary=args.get('revision_summary'),
                       generated_code=args.get('code'),viewed_images=list(self.delivered) or None)
            row['public_explanation_class']='B'
            if p.get('name')=='execute_python':
                self.code={'code':args.get('code'),'tool_step_id':event['sequence'],'response_id':self.response_id,
                           'arguments':args,'summary':self.summary,'viewed_images':list(self.delivered)}
                if isinstance(self.code['code'],str):
                    name=f"scripts/step_{event['sequence']:04d}.py"
                    (self.root/name).write_text(self.audit.redact(self.code['code']),encoding='utf-8')
                    self.code['script']=name
        elif kind in ('tool_return','controller_tool','tool_error','finish'):
            raw,args=parsed_arguments(self.call or {})
            row.update(information_class='C',tool_name=p.get('name') if kind=='controller_tool' else (self.call or {}).get('name'),
                       tool_arguments=raw,tool_arguments_raw=(self.call or {}).get('arguments'),
                       execution_result=p if kind!='tool_error' else None,
                       error=p if kind=='tool_error' else None,reasoning_summary=self.summary,
                       observation_summary=args.get('observation'),decision_summary=args.get('rationale'))
        elif kind in ('api_error','failure','classification_failure','cleanup_interrupted'):
            row['error']=p
        elif kind=='images_delivered':
            self.delivered += [dict(x,response_id=p.get('response_id')) for x in p['images']]
            row['viewed_images']=p['images']
        elif kind=='image_queued':
            src=self.root/p['archive']
            name=f"views/step_{event['sequence']:04d}.png"
            shutil.copyfile(src,self.root/name)
            row['queued_image']=dict(p,file=name)  # Queued is NOT delivered/viewed.
        row['response_id']=self.response_id
        self.append('trace.jsonl',row)
        if kind in ('tool_return','tool_error','finish'): self.capture()

    def capture(self):
        for path in sorted((self.root/'workspace').rglob('*.nii.gz')):
            path=safe_file(self.root/'workspace',path.relative_to(self.root/'workspace'))
            digest=sha256(path); key=(str(path.relative_to(self.root/'workspace')),digest)
            if key in self.known: continue
            index=len(self.candidates)+1; name=f'intermediate_masks/mask_v{index:03d}.nii.gz'
            shutil.copyfile(path,self.root/name)
            if sha256(self.root/name)!=digest: raise RuntimeError('Candidate changed during snapshot')
            self.known.add(key)
            meta={'version':index,'file':name,'sha256':digest,'source_path':key[0],
                  'tool_event_step_id':self.last_step,'response_id':self.response_id,
                  'generated_by':self.code,'reasoning_summary':self.summary,
                  'viewed_images':list(self.delivered),'revision_summary':None,
                  'cumulative_tokens':sum(u.get('total_tokens',0) for u in self.usage) if self.usage else None,
                  'elapsed_time':time.monotonic()-self.started,'timestamp':timestamp(),
                  'capture_boundary':'immediately after tool completion; or interruption finalization'}
            if self.code:
                args=self.code.get('arguments') or {}
                meta['public_rationale']=args.get('rationale')
                meta['revision_summary']=args.get('revision_summary')
            write_json(self.root/name.replace('.nii.gz','.json'),self.audit.redact(meta))
            self.candidates.append(meta)
            self.append('trace.jsonl',dict(dict.fromkeys(FIELDS),step_id=f'candidate-{index}',
                response_id=self.response_id,timestamp=meta['timestamp'],event_type='candidate_saved',information_class='D',
                candidate_mask=name,elapsed_time=meta['elapsed_time'],controller_summary='Preserved candidate bytes at tool boundary'))

    def finalize(self,result,provider=None):
        self.capture()
        final=next((c for c in reversed(self.candidates) if c['sha256']==result.get('final_sha256')),None)
        classification = bool(self.task and self.task.get('output') == 'classification')
        if result.get('status')=='completed' and classification:
            final = {'file':'final/prediction.json'}
        if result.get('status')=='completed' and not classification:
            if final is None: raise RuntimeError('Final mask has no preserved candidate')
            shutil.copyfile(self.root/'final/seg.nii.gz',self.root/'seg.nii.gz')
        write_json(self.root/'manifest.json',self.audit.redact({'version':1,'memory_free':True,'run_id':self.root.name,
            'status':result['status'],'final_candidate':final['file'] if final else None,'final_sha256':result.get('final_sha256'),
            'candidates':self.candidates,'reasoning_summary_status':self.response_status,
            'summary_parameter_status':getattr(provider,'summary_status','mock_or_unknown'),
            'limitations':['Candidates are captured at execution boundaries, not transient writes overwritten/deleted within one invocation.',
                           'Memory-free means case-isolated application context, not erasure of pretrained knowledge or server retention.']}))
        write_json(self.root/'token_usage.json',{'api_requests':result['api_requests'],'total_tokens':result['token_usage'],
            'is_lower_bound':result['token_usage_is_lower_bound'],'responses':self.usage,'elapsed_seconds':result['elapsed_seconds'],
            'additional_summary_api_requests':0})
        if classification:
            summary_text = (self.root/'reasoning_summary.jsonl').read_text().strip()
            (self.root/'control/reasoning_trace.md').write_text(summary_text+'\n' if summary_text else 'NO SUMMARY RETURNED\n')
        rows=[json.loads(x) for x in (self.root/'trace.jsonl').read_text().splitlines()]
        report=['# Classification process report' if classification else '# Segmentation process report','',f"Status: {result['status']}",
                f"Final candidate: {final['file'] if final else None}",'',
                'Generated by Controller from recorded events; no extra model request. A=native summary; B=public model statement; C=execution evidence; D=objective controller record.','']
        for row in rows:
            report.append(f"- Step {row['step_id']} / response {row['response_id']} / {row['event_type']} ({row['information_class']})")
            for key in ('reasoning_summary','model_public_text','observation_summary','decision_summary','tool_name','candidate_mask','error'):
                if row.get(key) is not None: report.append(f"  - {key}: {json.dumps(row[key],ensure_ascii=False)}")
        report+=['','Absent observations, summaries and revision explanations remain null; no anatomical localization or method is inferred from missing text.']
        (self.root/'process_report.md').write_text(self.audit.redact('\n'.join(report))+'\n',encoding='utf-8')
