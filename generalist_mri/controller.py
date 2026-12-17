"""Task-independent orchestration; no segmentation policy or model-code host execution."""
from pathlib import Path
from dataclasses import asdict
import json
import os
import re
import shutil
import time
import uuid
from .common import Audit, environment, safe_file, sha256, write_json, seal_run
from .config import Limits, normalize_task
from .imaging import inspect_volume, validate_mask
from .provider import OpenAIResponsesProvider, image_content
from .backends import make_backend
from .tools import TOOLS, SYSTEM, FULL_VISUAL_SYSTEM, CLASSIFICATION_TOOLS, CLASSIFICATION_SYSTEM, CLASSIFICATION_FULL_VISUAL_SYSTEM
from .classification import read_prediction, validate_prediction
from .lifecycle import RunInterrupted, atomic_copy, retire_delivered_images, prepare_submission, commit_submission
from .trace import ResearchTrace


class MRIAgent:
    def __init__(self, model, api_key=None, base_url=None, reasoning_effort=None, task=None,
                 backend="docker", limits=None, runs_dir="runs", provider_factory=None, env_file_status=None,
                 reasoning_summary=None, require_reasoning_summary_mode=False):
        self.model, self.api_key, self.base_url = model, api_key, base_url
        self.reasoning_effort, self.task = reasoning_effort, task
        self.limits = limits if isinstance(limits,Limits) else Limits(**(limits or {}))
        self.backend = backend
        self.runs_dir = Path(runs_dir)
        self.provider_factory = provider_factory
        self.env_file_status = env_file_status
        self.reasoning_summary = reasoning_summary if reasoning_summary is not None else os.environ.get("OPENAI_REASONING_SUMMARY", "auto")
        self.require_reasoning_summary_mode = require_reasoning_summary_mode

    def resume(self, run_dir, output=None, allow_api=False, allow_external_data=False):
        from .recovery import local_finish, seal_interrupted
        from .common import verify_seal
        parent=Path(run_dir).resolve()
        backend = make_backend(self.backend,self.limits) if isinstance(self.backend,str) else self.backend
        if parent.is_dir() and hasattr(backend, 'reap_expired'):
            # Maintenance must not append to or reseal the original run.
            maintenance = backend.reap_expired()
            if maintenance:
                receipt = parent/'recoveries'/('docker-reap-'+uuid.uuid4().hex)
                (receipt/'control').mkdir(parents=True)
                cleanup_audit = Audit(receipt/'control', [self.api_key,os.environ.get('OPENAI_API_KEY')])
                for event in maintenance:
                    cleanup_audit.event(event['kind'],event['payload'])
                write_json(receipt/'control/result.json', {'status':'maintenance','api_requests':0,
                           'parent_run':str(parent),'events':maintenance})
                seal_run(receipt)
        recovered=local_finish(parent,output,env_file_status=self.env_file_status)
        if self.env_file_status is not None:
            recovered['env_file_status']=self.env_file_status
        if recovered['status'] in ('completed', 'failed') or not allow_api: return recovered
        if not allow_external_data: raise ValueError('Resuming API work requires explicit authorized data transfer')
        if not (parent/'seal.json').exists():
            seal_interrupted(parent,'Stopped run checkpoint preserved before explicit resume')
        verify_seal(parent)
        previous=json.loads((parent/'control/task.json').read_text())
        if output is None:
            checkpoint_path=parent/'control/checkpoint.json'
            if not checkpoint_path.exists(): raise ValueError('Specify output for a legacy run')
            output=json.loads(checkpoint_path.read_text())['output']
        images={name:dict(v,path=str(parent/'inputs'/v['file'])) for name,v in previous['inputs'].items()}
        task={k:v for k,v in previous.items() if k not in ('inputs','reference','prompt')}
        if previous.get('output') == 'classification':
            task['inputs'] = previous['inputs']
        return self.solve(images,previous['prompt'],previous['reference'],output,task,True,_resume_from=parent)

    def solve(self, inputs, prompt, reference, output, task=None, allow_external_data=False, _resume_from=None):
        task = normalize_task(task or self.task or {})
        if reference not in inputs or not inputs:
            raise ValueError("Reference must name one of the provided images")
        classification = task.get("output") == "classification"
        fork_mode = getattr(self, "fork_mode", None)
        fork_parent = getattr(self, "fork_parent", None)
        direct = fork_mode == "Direct"
        if fork_mode in ("Direct", "Static", "Judge") and not fork_parent:
            raise ValueError(f"{fork_mode} requires a sealed Seed run")
        output_name = "prediction.json" if classification else "seg.nii.gz"
        if classification and not str(output).endswith(".json"):
            raise ValueError("Classification output must end in .json")
        if not classification and not str(output).endswith(".nii.gz"):
            raise ValueError("Output must end in .nii.gz")
        if Path(output).exists():
            raise FileExistsError("Output already exists; history is never overwritten")
        if not direct and not allow_external_data:
            raise ValueError("Explicit allow_external_data=True required before sending image pixels to API; use authorized data only")
        root = self.runs_dir.resolve() / (time.strftime("%Y%m%dT%H%M%S")+"-"+uuid.uuid4().hex)
        for directory in ("control","inputs","workspace","snapshots","final"):
            (root/directory).mkdir(parents=True, exist_ok=False)
        audit = Audit(root/"control", [self.api_key,os.environ.get("OPENAI_API_KEY")])
        started = time.monotonic()
        trace = ResearchTrace(root,audit,started)
        audit.observer = trace.event
        if self.env_file_status is not None:
            audit.event('env_file_status',self.env_file_status)
        backend = None
        provider = None
        result = {"run_id":root.name,"run_dir":str(root),"status":"failed","failure_reason":None}
        if self.env_file_status is not None:
            result['env_file_status']=self.env_file_status
        tool_count, generated_calls, iteration = 0, 0, 0
        seen_inputs, seen_masks, pending = set(), set(), []
        render_records = {}
        history = []
        inflight = False
        flow=None
        submitted = False
        classification_failure = None
        prior_result = None
        prior_tokens = 0
        prior_incomplete = False
        import fcntl
        run_lock = (root/'run.lock').open('a')
        fcntl.flock(run_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        def checkpoint(phase):
            write_json(root/'control'/'checkpoint.json',audit.redact({
                'version':1,'phase':phase,'pid':os.getpid(),'output':str(Path(output).resolve()),
                'inflight_request':inflight,'iteration':iteration,'tool_count':tool_count,
                'generated_calls':generated_calls,'seen_inputs':sorted(seen_inputs),'seen_masks':sorted(seen_masks),
                'pending_images':pending,'render_records':render_records,'history':history,
                'elapsed_seconds':time.monotonic()-started,
                'api_requests':provider.calls if provider else 0,'tokens':provider.tokens if provider else 0}))
        def queue_image(path,record):
            if path.stat().st_size > self.limits.max_file_mb*1024*1024: raise ValueError('PNG exceeds file budget')
            payload=image_content(path.read_bytes())
            archived=root/'snapshots'/f'view-{tool_count:04d}.png'
            if not archived.exists(): atomic_copy(path,archived)
            pending.append(record)
            audit.event('image_queued',dict(record,archive=str(archived.relative_to(root))))
            return payload
        try:
            records = {}
            for index,(name,value) in enumerate(inputs.items()):
                if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]{0,63}",name):
                    raise ValueError("Use short neutral input names with letters/digits/_/-")
                meta = dict(value) if isinstance(value,dict) else {"path":str(value)}
                source = Path(meta.pop("path")).resolve()
                if not source.name.endswith(".nii.gz"):
                    raise ValueError("Input must be .nii.gz")
                filename = task["inputs"][name]["file"] if classification else f"image_{index:03d}.nii.gz"
                if classification and (len(inputs) != 1 or set(inputs) != set(task["inputs"])):
                    raise ValueError("Classification input must match the declared single staged input")
                dest = root/"inputs"/filename
                shutil.copyfile(source,dest)
                digest = sha256(dest)
                if digest != sha256(source):
                    raise ValueError("Source changed while staging")
                records[name] = dict(meta,file=filename,sha256=digest)
            task.update(inputs=records,reference=reference,prompt=prompt)
            write_json(root/"inputs"/"task.json",task)
            write_json(root/"control"/"task.json",task)
            write_json(root/"control"/"controller_environment.json",environment())
            write_json(root/"control"/"source_hashes.json",{
                str(p.relative_to(Path(__file__).parent.parent)):sha256(p)
                for p in sorted(Path(__file__).parent.glob("*.py"))})
            source_archive = root/"control"/"framework_source"
            source_archive.mkdir()
            for source in Path(__file__).parent.glob("*.py"):
                shutil.copyfile(source,source_archive/source.name)
            paths = {k:str(root/"inputs"/v["file"]) for k,v in records.items()}
            resume_note=None
            if _resume_from:
                from .common import verify_seal
                parent=Path(_resume_from); old_seal=verify_seal(parent)
                allowed_hashes=set(old_seal['files'].values())
                if 'control/result.json' not in old_seal['files']:
                    raise ValueError('Resume requires a sealed usage receipt')
                prior_result=json.loads((parent/'control/result.json').read_text())
                old_task=json.loads((parent/'control/task.json').read_text())
                for field in ('prompt','reference','labels','background_label','dtype','output','classes','positive_class','score_field','decision_threshold','classification_format'):
                    if old_task.get(field)!=task.get(field): raise ValueError('Resume must match the identical current task')
                if {k:v['sha256'] for k,v in old_task['inputs'].items()}!={k:v['sha256'] for k,v in records.items()}:
                    raise ValueError('Cross-case resume forbidden')
                for key,value in old_task['inputs'].items():
                    if sha256(parent/'inputs'/value['file'])!=value['sha256']: raise ValueError('Resume input changed')
                inherited=[]
                for p in sorted((parent/'workspace').rglob('*')):
                    if not p.is_file(): continue
                    p=safe_file(parent/'workspace',str(p.relative_to(parent/'workspace')))
                    if sha256(p) not in allowed_hashes: continue
                    dest=root/'workspace'/'resume'/p.relative_to(parent/'workspace')
                    atomic_copy(p,dest); inherited.append(str(dest.relative_to(root/'workspace')))
                old_events=[json.loads(s) for s in (parent/'control/events.jsonl').read_text().splitlines()]
                generated_calls=sum(e['kind']=='tool_call' and e['payload'].get('name')=='execute_python' for e in old_events)
                public_text=[c['text'] for e in old_events if e['kind']=='api_response'
                             for item in e['payload'].get('output',[]) if item.get('type')=='message'
                             for c in item.get('content',[]) if c.get('type')=='output_text']
                resume_note={'parent_run':parent.name,'inherited_files':inherited,'prior_public_observations':public_text,
                    'instructions':'Continue this same case from saved candidate/code, not from scratch unless revision is necessary. Re-observe actual input/candidate pixels and call finish when satisfied. Last in-flight request may have unknown outcome. No GT or evaluation is supplied.'}
                audit.event('resume_parent',resume_note)
            if fork_mode in ('Direct', 'Static', 'Judge'):
                from .forkflow import Flow
                from .judge import JudgeFlow

                cls = Flow if direct else JudgeFlow
                flow = cls(fork_mode, root, task, paths, audit, fork_parent)
                seen_inputs,seen_masks,generated_calls = flow.start(history)
                prior_result = flow.seed_result
                trace.context(history,task,fork_parent)
            if prior_result is not None:
                prior_tokens = prior_result.get('cumulative_token_usage', prior_result.get('token_usage'))
                if type(prior_tokens) is not int or prior_tokens < 0:
                    prior_tokens = None
                prior_incomplete = prior_tokens is None or prior_result.get(
                    'cumulative_token_usage_is_lower_bound', prior_result.get('token_usage_is_lower_bound', True)
                )

            if direct:
                audit.event("backend", {"backend": "sealed_seed_delivery", "uses_worker": False})
                flow.commit(result,'direct_at_fork')
                submitted = True
            elif prior_incomplete or prior_tokens >= self.limits.max_total_tokens:
                raise RuntimeError('Case token budget exhausted or prior usage is incomplete')
            if not submitted:
                backend = make_backend(self.backend,self.limits) if isinstance(self.backend,str) else self.backend
                if getattr(backend,'_memory_free_run_id',None):
                    raise ValueError('Backend instances may not be reused across runs')
                backend._memory_free_run_id=root.name
                if hasattr(backend, 'reap_expired'):
                    backend.reap_expired(audit)
            if not submitted:
                inspection = inspect_volume(paths,reference)
                write_json(root/"control"/"input_inspection.json",inspection)
                identity = backend.preflight()
                if not backend.isolated:
                    raise RuntimeError("Backend has no system isolation; execution refused")
                audit.event("backend",identity)
                if self.provider_factory:
                    provider = self.provider_factory()
                else:
                    if (self.env_file_status or {}).get('status')=='invalid':
                        raise ValueError('Controller configuration could not be parsed')
                    provider = OpenAIResponsesProvider(self.model,self.api_key,self.base_url,self.reasoning_effort,self.limits,
                        reasoning_summary=self.reasoning_summary,
                        require_reasoning_summary_mode=self.require_reasoning_summary_mode)
                provider.audit = audit
                if provider.calls or provider.tokens or getattr(provider,'_memory_free_run_id',None):
                    raise ValueError('Provider context may not be reused across cases')
                provider._memory_free_run_id=root.name
                provider.tokens = prior_tokens
                provider.deadline=started+self.limits.max_wall_seconds
                audit.event("configuration", {"requested_model":self.model,"base_url":provider.base_url,
                                              "reasoning_effort":self.reasoning_effort,"limits":asdict(self.limits),
                                              "reasoning_summary":self.reasoning_summary,
                                              "require_reasoning_summary_mode":self.require_reasoning_summary_mode,
                                              "data_transfer_authorized":True,
                                              **({'backend_resource_policy':identity['resource_policy']}
                                                 if 'resource_policy' in identity else {})})
                if flow is None:
                    history = [{"role":"system","content":(CLASSIFICATION_FULL_VISUAL_SYSTEM if self.limits.full_visual_context else CLASSIFICATION_SYSTEM) if classification else (FULL_VISUAL_SYSTEM if self.limits.full_visual_context else SYSTEM)},
                               {"role":"user","content":json.dumps({"task":task,"inspection":inspection},ensure_ascii=False)}]
                    if resume_note: history.append({'role':'user','content':json.dumps(resume_note)})
                    history.append({'role':'user','content':json.dumps({
                        'worker_filesystem':{'inputs':{k:'/inputs/'+v['file'] for k,v in records.items()},
                                             'task':'/inputs/task.json','workspace':'/workspace'},
                        'execution':('execute_python starts a fresh Python process inside the explicitly selected isolated worker. Read-only inputs; save results under /workspace. No predefined Python globals.' if classification else 'execute_python starts a fresh Python process inside the isolated Docker worker. Read-only inputs; save candidates under /workspace. No predefined Python globals.'),
                        'generic_helpers':'from generalist_mri.imaging import load_volume, save_mask; load_volume(path) returns (nibabel_image, array); save_mask(array, reference_path, output_path, labels, dtype) preserves reference geometry. NumPy, SciPy, nibabel, SimpleITK and scikit-image are installed.'})})
                envcode = "import json,sys,importlib.metadata as m\nprint(json.dumps({'python':sys.version,'packages':{d.metadata['Name']:d.version for d in m.distributions()}}))\n"
                (root/"workspace"/"environment_probe.py").write_text(envcode)
                env = backend.invoke("execute_python",{"code_path":"environment_probe.py"},root/"inputs",root/"workspace")
                write_json(root/"control"/"worker_environment.json",env)
                audit.event('controller_tool',{'name':'execute_python','purpose':'generic environment probe','reply':env})
                if not env.get("ok") or env.get("result",{}).get("exit_code") != 0:
                    raise RuntimeError("Worker environment probe failed")
            if fork_mode == 'Seed':
                from .forkflow import Flow
                from .judge import ScalarSeed

                cls = ScalarSeed if classification else Flow
                flow = cls(fork_mode, root, task, paths, audit)
                seen_inputs,seen_masks,generated_calls = flow.start(history)
            if fork_parent is None:
                trace.context(history,task,_resume_from)
            for iteration in range(1,self.limits.max_iterations+1):
                if submitted:break
                remaining = self.limits.max_wall_seconds-(time.monotonic()-started)
                if remaining <= 0 or tool_count >= self.limits.max_tool_calls:
                    raise RuntimeError("Wall-time or tool-call budget exhausted")
                tools = CLASSIFICATION_TOOLS if classification else TOOLS
                if flow:
                    tools=flow.tools(tools)
                    if flow.mode in ('Static','Judge'):
                        state=flow.monitor(pending,provider,self.limits,remaining)
                        audit.event('state_monitor',state)
                        history.append({'role':'user','content':'Current case state '+json.dumps(state)})
                    audit.event('fork_gate',{'mode':flow.mode,'saved':len(flow.saved),'tool_schema_names':[t['name'] for t in tools]})
                inflight=True
                checkpoint('api_pending')
                response = provider.respond(history,tools,audit,parallel_tool_calls=False,
                                            timeout=min(remaining,self.limits.api_timeout_seconds))
                inflight=False
                if provider.tokens > self.limits.max_total_tokens:
                    raise RuntimeError('Case token budget exceeded by reported usage')
                # These images were in this actual completed API request, not merely rendered.
                for record in pending:
                    if record["kind"] == "input":
                        seen_inputs.update(record["images"])
                    elif record["kind"] == "overlay":
                        seen_masks.add(record["mask_sha256"])
                if flow and (flow.mode in ('Judge','Static') or getattr(flow,'needs_scalar_receipt',False)) and response.get('status')!='completed':
                    raise RuntimeError('judge verification incomplete')
                if pending:
                    audit.event('images_delivered',{'response_id':response.get('id'),'images':pending})
                if flow:
                    flow.receipts(pending,seen_inputs)
                    if flow.mode=='Seed' and flow.saved:
                        flow.freeze(history,seen_inputs,seen_masks,generated_calls)
                        flow.commit(result,'first_eligible');submitted=True
                        break
                pending = []
                retired=0 if self.limits.full_visual_context else retire_delivered_images(history)
                if retired: audit.event('context_images_retired',{'count':retired})
                outputs = response.get("output",[])
                prefix_end=len(history)
                history.extend(outputs)
                checkpoint('response_received')
                calls = [x for x in outputs if x.get("type") == "function_call"]
                if not calls:
                    history.append({"role":"user","content":"Continue with tools, or call finish with a failure_reason. Text alone does not submit a result."})
                for call in calls:
                    tool_count += 1
                    if tool_count > self.limits.max_tool_calls or time.monotonic()-started > self.limits.max_wall_seconds:
                        raise RuntimeError("Execution budget exhausted")
                    name = call["name"]
                    audit.event("tool_call",call)
                    image_payload = None
                    args = {}
                    try:
                        args = json.loads(call["arguments"])
                        if not isinstance(args,dict):
                            raise ValueError("Tool arguments must be an object")
                        if flow:flow.check(name,args)
                        public_args=dict(args)
                        if flow and name=='case_decision':
                            reply,image_payload=flow.execute(args,backend,queue_image,provider,self.limits,started,response.get('usage') or {},result)
                            if result['status']=='completed':
                                submitted=True
                                break
                        elif flow and name=='review_result':
                            if flow.review(args):
                                flow.commit(result,'model_accepted_saved');submitted=True
                                break
                            reply={'ok':True,'result':'Correction authorized under current policy.'}
                        elif name == "list_inputs":
                            reply = {"ok":True,"result":task}
                        elif name == "view_image":
                            path = safe_file(root/"workspace",args["path"])
                            if path.stat().st_size > self.limits.max_file_mb*1024*1024:
                                raise ValueError("PNG exceeds file budget")
                            content = path.read_bytes()
                            record = render_records.get(str(path),{"kind":"unverified","images":[]})
                            if record.get("png_sha256") != sha256(path):
                                record = {"kind":"unverified","images":[]}
                            record=dict(record,path=str(path.relative_to(root/'workspace')))
                            image_payload = queue_image(path,record)
                            reply = {"ok":True,"result":{"image_sha256":sha256(path),"bytes":len(content),"provenance":record}}
                        elif name == "finish":
                            if classification:
                                if args.get("failure_reason"):
                                    filename = next(iter(records.values()))['file']
                                    prediction = {'file': filename, task['score_field']: None,
                                                  'prediction': None, 'error': args['failure_reason']}
                                    validation = validate_prediction(prediction, task)
                                else:
                                    path = safe_file(root/"workspace", args["prediction"])
                                    prediction, validation = read_prediction(path, task)
                                if not validation['analysis_succeeded']:
                                    failure_path = root/'control/classification_failure.json'
                                    prediction['error'] = audit.redact(prediction['error'])
                                    write_json(failure_path, prediction)
                                    classification_failure = failure_path
                                    result['failure_reason'] = prediction['error']
                                    audit.event("classification_failure", {"error": prediction['error']})
                                    break
                                if not seen_inputs or not generated_calls:
                                    raise ValueError("Must execute code and send actual input pixels before successful classification finish")
                            else:
                                if args.get("failure_reason"):
                                    raise RuntimeError("Agent reported failure: "+args["failure_reason"])
                                path = safe_file(root/"workspace",args["mask"])
                                validation = validate_mask(path,paths[reference],task["labels"],task["dtype"])
                                if not validation["valid"]:
                                    raise ValueError(json.dumps(validation))
                                if not seen_inputs or sha256(path) not in seen_masks or not generated_calls:
                                    raise ValueError("Must execute code and send input AND exact candidate overlay pixels to the model before finish")
                            if not args.get("observation") or not args.get("rationale"):
                                raise ValueError("Public visual observation and rationale required")
                            if flow and flow.mode=='Seed':
                                if path.name!=flow.initial or (flow.staged and sha256(path) not in flow.staged):
                                    raise ValueError('finish the first designated candidate')
                            if getattr(flow, 'needs_scalar_receipt', False):
                                if args['prediction'].removeprefix('/workspace/') != flow.initial:
                                    raise ValueError('Use the designated initial classification filename')
                                flow.stage(flow.initial,args)
                                reply={'ok':True,'result':{'awaiting_exact_scalar_overlay':True}}
                            else:
                                submission=prepare_submission(root,path,args,validation)
                                if flow:
                                    flow.preserve(submission,path,'native model finish')
                                    if flow.mode=='Seed':flow.freeze(history[:prefix_end],seen_inputs,seen_masks,generated_calls)
                                    result['delivery']='model_finish'
                                audit.event('submission_prepared',submission)
                                checkpoint('ready_to_commit')
                                final=commit_submission(root,submission)
                                submitted=True
                                audit.event("finish",dict(args,validation=validation))
                                result.update(status="completed",final=str(final),final_sha256=sha256(final))
                                checkpoint('submitted')
                                break
                        else:
                            if name not in {t.get("name") for t in tools}:
                                raise ValueError("Unknown or unavailable tool")
                            if name == "execute_python":
                                if not seen_inputs:
                                    raise ValueError("View input pixels before running Python code")
                                if not args.get("rationale"):
                                    raise ValueError("Public rationale required")
                                code = audit.redact(args["code"])
                                filename = f"agent_{tool_count:04d}.py"
                                (root/"control"/filename).write_text(code)
                                if flow and flow.parent:filename="branch_"+filename
                                (root/"workspace"/filename).write_text(code)
                                args = {"code_path":filename}
                                generated_calls += 1
                            # Check host-visible names before invoking any backend.
                            for value in args.get("images",[]):
                                if value not in paths:
                                    safe_file(root/"workspace",value)
                            for key in ("mask","output"):
                                if key in args:
                                    safe_file(root/"workspace",args[key],must_exist=key != "output")
                            auto_view = args.pop('view',True) if name in ('render_slices','render_overlay') else False
                            reply = backend.invoke(name,args,root/"inputs",root/"workspace",
                                                   timeout=min(self.limits.tool_timeout_seconds,self.limits.max_wall_seconds-(time.monotonic()-started)))
                            if reply.get("ok") and name in ("render_slices","render_overlay"):
                                p = safe_file(root/"workspace",args["output"])
                                rec = {"png_sha256":sha256(p),"images":args["images"],
                                       "kind":"input" if name == "render_slices" and any(n in paths for n in args["images"]) else "unverified"}
                                if name == "render_overlay":
                                    rec.update(kind="overlay",mask_sha256=sha256(safe_file(root/"workspace",args["mask"])))
                                render_records[str(p)] = rec
                                if auto_view:
                                    rec=dict(rec,path=str(p.relative_to(root/'workspace')))
                                    image_payload=queue_image(p,rec)
                                    reply['pixels_attached']=True
                                    if name=='render_overlay':
                                        reply['next_step']='Review these actual pixels. If satisfactory, call finish with this mask, observation and rationale; finish validates locally. Revise or inspect further if needed.'
                        if flow and flow.mode not in ('Judge','Static'):flow.after(name,public_args,reply,seen_inputs)
                        if getattr(flow,'needs_scalar_receipt',False) and flow.staged and not flow.saved:
                            image_payload=flow.annotate(queue_image)
                        audit.event("tool_return",{"name":name,"reply":reply})
                    except Exception as exc:
                        if flow and flow.mode in ('Judge','Static'):
                            audit.event('judge_action_error',{'action':args.get('selected_action') if isinstance(args,dict) else None,'error':str(exc)})
                            raise RuntimeError('judge transaction failed: '+str(exc)) from exc
                        if name == "finish" and args.get("failure_reason"):
                            raise
                        reply = {"ok":False,"error":f"{type(exc).__name__}: {exc}"}
                        audit.event("tool_error",reply)
                    history.append({"type":"function_call_output","call_id":call["call_id"],"output":json.dumps(reply)})
                    if image_payload:
                        history.append({"role":"user","content":[{"type":"input_text","text":"Actual PNG pixels: "+pending[-1].get('path','')+". Inspect and describe visible findings."},image_payload]})
                    self._snapshot(root,tool_count)
                    checkpoint('tools_completed')
                    if flow and flow.mode=='Seed' and flow.saved:
                        flow.freeze(history,seen_inputs,seen_masks,generated_calls)
                        flow.commit(result,'first_eligible');submitted=True
                        break
                if classification_failure is not None:
                    break
                if result["status"] == "completed":
                    break
            else:
                raise RuntimeError("Maximum iterations reached")
        except (Exception,RunInterrupted,KeyboardInterrupt) as exc:
            if isinstance(exc,(RunInterrupted,KeyboardInterrupt)):
                result['status']='interrupted'
            result["failure_reason"] = audit.redact(f"{type(exc).__name__}: {exc}")
            audit.event("failure",result["failure_reason"])
            msg=str(exc).lower()
            budget=isinstance(exc,(RunInterrupted,KeyboardInterrupt)) or type(exc).__name__ in ('APITimeoutError','APIConnectionError','RateLimitError','InternalServerError') or any(k in msg for k in ('budget','maximum iterations','context preflight','deadline','request limit','request cap','wall-time','timed out'))
            if flow and flow.ready and flow.saved and (budget or (flow.mode in ('Judge','Static') and ('judge transaction failed' in msg or 'judge verification incomplete' in msg))) and not submitted:
                if flow.mode=='Seed' and not (root/'control/fork.json').exists():flow.freeze(history[:locals().get('prefix_end',len(history))],seen_inputs,seen_masks,generated_calls)
                flow.commit(result,'fallback_after_'+type(exc).__name__);submitted=True
                result['continuation_error']=result['failure_reason'];result['failure_reason']=None
        finally:
            stage_tokens = (provider.tokens - prior_tokens if provider.usage_known else None) if provider else 0
            stage_incomplete = inflight or bool(getattr(provider,'uncertain_usage',False)) or stage_tokens is None
            cumulative = prior_tokens + stage_tokens if prior_tokens is not None and stage_tokens is not None else None
            result.update(iterations=iteration,tool_calls=tool_count,elapsed_seconds=time.monotonic()-started,
                          api_requests=provider.calls if provider else 0,
                          api_request_scope="Responses API; worker operations are separate audit events",
                          token_usage=stage_tokens, token_usage_is_lower_bound=stage_incomplete,
                          cumulative_token_usage=cumulative,
                          cumulative_token_usage_is_lower_bound=stage_incomplete or prior_incomplete,
                          max_total_tokens=self.limits.max_total_tokens,
                          returned_models=sorted(provider.returned_models) if provider else [])
            # Persist local state BEFORE remote cleanup; interruption cannot erase downloads.
            checkpoint('submitted' if submitted else result['status'])
            write_json(root/"control"/"result.json",result)
            if result['status']=='completed' or classification_failure is not None:
                try:
                    atomic_copy(classification_failure or (root/'final'/output_name),output)
                    result['output']=str(Path(output).resolve())
                except Exception as exc:
                    result['export_error']=audit.redact(str(exc))
                    if result['status']=='completed':
                        result['status']='export_pending'
                    audit.event('export_pending',result['export_error'])
                write_json(root/'control'/'result.json',result)
            if hasattr(backend,"close"):
                try: backend.close()
                except (Exception,RunInterrupted,KeyboardInterrupt) as exc:
                    audit.event('cleanup_interrupted',str(exc))
            trace.finalize(result,provider)
            result["seal_sha256"] = seal_run(root)
            run_lock.close()
        return result

    def _snapshot(self,root,number):
        total = 0
        for p in sorted((root/"workspace").rglob("*")):
            if p.is_symlink():
                raise RuntimeError("Worker created symlink; refusing archive")
            if p.is_file():
                safe_file(root/"workspace",str(p.relative_to(root/"workspace")))
                total += p.stat().st_size
                if total > self.limits.max_workspace_mb*1024*1024:
                    raise RuntimeError("Workspace budget exceeded")
                if p.name.endswith((".nii.gz",".png",".py",".json")):
                    dest = root/"snapshots"/f"tool-{number:04d}"/p.relative_to(root/"workspace")
                    dest.parent.mkdir(parents=True,exist_ok=True)
                    shutil.copyfile(p,dest)
