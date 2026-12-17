"""Seal an already-stopped interrupted run without inventing success or resuming inference."""
from pathlib import Path
from datetime import datetime
import json
import os
from .common import Audit,write_json,seal_run
from .env import load_controller_env


def seal_interrupted(root, reason):
    root=Path(root).resolve()
    if (root/'control'/'result.json').exists() or (root/'seal.json').exists():
        raise ValueError('Already finalized; refusing to rewrite history')
    events=[json.loads(s) for s in (root/'control'/'events.jsonl').read_text().splitlines()]
    if any(e['kind']=='finish' for e in events):
        raise ValueError('finish already recorded; requires separate reconciliation')
    env_file_status=load_controller_env()
    audit=Audit(root/'control',[os.environ.get('OPENAI_API_KEY')],resume=True)
    reason=audit.redact(reason)
    audit.event('interruption_recovery',{'reason':reason,'no_new_inference':True,
                                       'env_file_status':env_file_status})
    responses=[e for e in events if e['kind']=='api_response']
    validations=[e['payload']['reply']['result'] for e in events if e['kind']=='tool_return' and e['payload'].get('name')=='validate_mask' and e['payload']['reply'].get('ok')]
    result={'run_id':root.name,'run_dir':str(root),'status':'interrupted','failure_reason':reason,
            'env_file_status':env_file_status,
            'api_requests':sum(e['kind']=='api_request' for e in events),
            'api_request_scope':'Responses API; worker operations separately audited',
            'token_usage':sum((e['payload'].get('usage') or {}).get('total_tokens',0) for e in responses),
            'token_usage_is_lower_bound':True,'unresolved_final_request':True,
            'returned_models':sorted({e['payload'].get('model','not_reported') for e in responses}),
            'tool_calls':sum(e['kind']=='tool_call' for e in events),
            'iterations':sum(e['kind']=='api_request' for e in events),
            'elapsed_seconds_lower_bound':(datetime.fromisoformat(events[-1]['time'])-datetime.fromisoformat(events[0]['time'])).total_seconds(),
            'last_candidate_validation':validations[-1] if validations else None,
            'final_submission_completed':False}
    write_json(root/'control'/'result.json',result)
    result['seal_sha256']=seal_run(root)
    return result


def local_finish(run_dir, output=None, env_file_status=None):
    """No API. Only a durably accepted MODEL finish can be committed/exported."""
    import fcntl
    import shutil
    import uuid
    from .common import verify_seal, sha256, safe_file
    from .imaging import validate_mask
    from .lifecycle import atomic_copy
    root=Path(run_dir).resolve()
    with (root/'run.lock').open('a') as lock:
        try: fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError: raise RuntimeError('Run is still active; do not resume concurrently')
        if (root/'seal.json').exists(): verify_seal(root)
        Audit(root/'control',resume=True)
        submission_path=root/'control'/'submission.json'
        if not submission_path.exists():
            failure_path = root/'control/classification_failure.json'
            if failure_path.is_file():
                failure = json.loads(failure_path.read_text())
                return {'status':'failed','run_dir':str(root),'api_requests':0,
                        'failure_reason':failure['error']}
            return {'status':'needs_model_finish','run_dir':str(root),'api_requests':0,
                    'reason':'No accepted finish in durable state. Valid candidates alone do not authorize success.'}
        submission=json.loads(submission_path.read_text())
        events=[json.loads(s) for s in (root/'control/events.jsonl').read_text().splitlines()]
        authorized=any(e['kind']=='tool_call' and e['payload'].get('name')=='finish'
                       and json.loads(e['payload']['arguments'])==submission['arguments'] for e in events)
        if not authorized or submission.get('authorized_by')!='model_finish':
            raise ValueError('Missing actual model finish evidence')
        source=safe_file(root,submission['candidate']); digest=sha256(source)
        if digest!=submission['candidate_sha256']: raise ValueError('Submission candidate modified')
        task=json.loads((root/'control/task.json').read_text())
        ref=root/'inputs'/task['inputs'][task['reference']]['file']
        if sha256(ref)!=task['inputs'][task['reference']]['sha256']: raise ValueError('Reference changed')
        if task.get('output', 'segmentation') not in ('classification', 'segmentation'):
            raise ValueError('Unsupported task output type')
        classification = task.get('output') == 'classification'
        output_name = 'prediction.json' if classification else 'seg.nii.gz'
        if classification:
            from .classification import read_prediction
            prediction, validation = read_prediction(source,task)
            if not validation['analysis_succeeded']:
                return {'status':'failed','run_dir':str(root),'api_requests':0,
                        'failure_reason':prediction['error']}
        else:
            validation=validate_mask(source,ref,task['labels'],task['dtype'])
        if not validation['valid']: raise ValueError('Submission candidate invalid')
        if output is None:
            state=json.loads((root/'control/checkpoint.json').read_text()); output=state['output']
        output=Path(output).resolve()
        if output.exists() and sha256(output)!=digest: raise FileExistsError('Output contains a different file')
        receipt=root/'recoveries'/uuid.uuid4().hex
        (receipt/'control').mkdir(parents=True); (receipt/'final').mkdir()
        if env_file_status is not None:
            Audit(receipt/'control',[os.environ.get('OPENAI_API_KEY')]).event('env_file_status',env_file_status)
        atomic_copy(source,receipt/'final'/output_name)
        if not output.exists(): atomic_copy(source,output)
        shutil.copyfile(root/'control/task.json',receipt/'control/task.json')
        report={'status':'completed','mode':'recovered_accepted_submission','parent_run':str(root),
                'run_dir':str(receipt),'run_id':receipt.name,'final':str(receipt/'final'/output_name),
                'output':str(output),'final_sha256':digest,'validation':validation,'api_requests':0,'token_usage':0}
        if env_file_status is not None:report['env_file_status']=env_file_status
        write_json(receipt/'control/submission.json',submission)
        write_json(receipt/'control/result.json',report)
        report['seal_sha256']=seal_run(receipt)
        return report
