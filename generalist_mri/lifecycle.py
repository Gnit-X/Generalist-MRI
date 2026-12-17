"""Durable, task-independent commit and context operations. No model inference."""
from pathlib import Path
import base64
import hashlib
import os
import shutil
import tempfile
from .common import sha256, write_json, sync_directory


class RunInterrupted(BaseException):
    """Do not swallow process interruption as a retryable tool/API error."""


def atomic_copy(source,destination,overwrite=False):
    destination=Path(destination); destination.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(prefix='.'+destination.name+'-',dir=destination.parent)
    try:
        with os.fdopen(fd,'wb') as target, open(source,'rb') as src:
            shutil.copyfileobj(src,target); target.flush(); os.fsync(target.fileno())
        if overwrite:
            os.replace(tmp,destination)
        else:
            # link publishes the fully written file atomically, with no clobber.
            os.link(tmp,destination); os.unlink(tmp)
        sync_directory(destination.parent)
    finally:
        if os.path.exists(tmp): os.unlink(tmp)


def retire_delivered_images(history):
    """Keep all text/code history; pixels can be requested again with view_image."""
    count=0
    for message in history:
        content=message.get('content')
        if not isinstance(content,list): continue
        for i,item in enumerate(content):
            url=item.get('image_url','')
            if item.get('type')=='input_image' and url.startswith('data:image/png;base64,'):
                digest=hashlib.sha256(base64.b64decode(url.split(',',1)[1])).hexdigest()
                content[i]={'type':'input_text','text':f'PNG {digest} was delivered in a completed request. Pixels are archived; use view_image with the path above to inspect again if needed.'}
                count+=1
    return count


def prepare_submission(root,mask,args,validation):
    """Called ONLY after an actual model finish and all original acceptance gates."""
    root=Path(root); digest=sha256(mask)
    suffix = '.json' if validation.get('output') == 'classification' else '.nii.gz'
    archived=root/'snapshots'/'candidates'/(digest+suffix)
    if not archived.exists(): atomic_copy(mask,archived)
    submission={'version':1,'authorized_by':'model_finish','candidate_sha256':digest,
                'candidate':str(archived.relative_to(root)),'arguments':args,'validation':validation}
    if validation.get('output') == 'classification':
        submission['output'] = validation['output']
    write_json(root/'control'/'submission.json',submission)
    return submission


def commit_submission(root,submission):
    root=Path(root); source=root/submission['candidate']; final=root/'final'/('prediction.json' if submission.get('output') == 'classification' else 'seg.nii.gz')
    if sha256(source)!=submission['candidate_sha256']: raise ValueError('Candidate changed after accepted finish')
    if final.exists():
        if sha256(final)!=submission['candidate_sha256']: raise ValueError('Conflicting final file')
    else: atomic_copy(source,final)
    return final
