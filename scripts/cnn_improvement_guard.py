"""Independent watchdog, armed as container entrypoint before SSH/environment setup.

Uses only provider-injected credentials, scoped operationally to this Pod ID.
The host operator separately monitors deadlines through the MCP control plane.
"""
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import urllib.request


def bounded_deadline(initial,absolute,override):
    return min(float(override.get('deadline',initial)),float(absolute))


def stop_reason(root,deadline,now):
    root=Path(root)
    if now>=deadline:
        return 'budget-deadline'
    if (root/'backup-verified.json').exists():
        return 'local-backup-verified'
    if (root/'job-failed.json').exists():
        return 'job-failed'
    marker=root/'training-artifacts-verified.json'
    if marker.exists():
        try:
            receipt=json.loads(marker.read_text())
        except (ValueError,OSError):
            return None
        if receipt.get('passed') is True and receipt.get('files'):
            return 'training-artifacts-verified'
    return None


def main():
    initial,absolute,root=float(sys.argv[1]),float(sys.argv[2]),Path(sys.argv[3])
    root.mkdir(parents=True,exist_ok=True)
    token=os.environ.get('RUNPOD_POD_API_KEY') or os.environ.get('RUNPOD_API_KEY')
    pod=os.environ.get('RUNPOD_POD_ID')
    if not token or not pod:
        raise RuntimeError('Missing provider-injected stop credential; operator must stop Pod')
    # This official image has openssh installed. Avoid its unrelated Jupyter startup.
    subprocess.run(['ssh-keygen','-A'],check=True,stdout=subprocess.DEVNULL)
    ssh=Path('/root/.ssh')
    ssh.mkdir(mode=0o700,exist_ok=True)
    (ssh/'authorized_keys').write_text(os.environ['PUBLIC_KEY'].strip()+'\n')
    (ssh/'authorized_keys').chmod(0o600)
    Path('/run/sshd').mkdir(exist_ok=True)
    subprocess.run(['/usr/sbin/sshd'],check=True)
    (root/'guard.json').write_text(json.dumps(dict(status='armed',pod_id=pod,initial_deadline=initial,absolute_deadline=absolute)))
    while True:
        override=json.loads((root/'deadline.json').read_text()) if (root/'deadline.json').exists() else {}
        deadline=bounded_deadline(initial,absolute,override)
        reason=stop_reason(root,deadline,time.time())
        if reason:
            break
        time.sleep(5)
    subprocess.run(['sync'],timeout=10,check=False)
    for attempt in range(12):
        try:
            req=urllib.request.Request(f'https://api.runpod.io/v2/pods/{pod}/action',
                data=json.dumps(dict(action='stop')).encode(),method='POST',
                headers={'Authorization':'Bearer '+token,'Content-Type':'application/json'})
            with urllib.request.urlopen(req,timeout=20) as response:
                if response.status not in (200,202,204):
                    raise RuntimeError('Provider rejected stop')
            (root/'guard.json').write_text(json.dumps(dict(status='stop-requested',pod_id=pod,reason=reason,unix=time.time())))
            return
        except Exception as exc:
            (root/'guard.json').write_text(json.dumps(dict(status='retry',attempt=attempt+1,error_type=type(exc).__name__)))
            time.sleep(5)
    raise RuntimeError('Self-stop failed; external control-plane stop required')


if __name__=='__main__':
    main()
