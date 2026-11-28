"""Allowlisted private training package, with complete checksummed source/data manifest."""
import argparse
import io
import json
from pathlib import Path
import subprocess
import tarfile

from chessengine.common import digest, read_json
from chessengine.cnn_improve_data import preflight


def package(root,reference,output):
    root,reference,output=map(Path,(root,reference,output))
    data=preflight(root)
    audit=read_json(root/'data-audit.json')
    if audit.get('passed') is not True or audit['dataset_sha256']!=digest(root/'dataset.json'):
        raise ValueError('Independent data audit gate failed')
    source=sorted(Path('src/chessengine').rglob('*.py'))
    source += [Path('configs/cnn-improvement.json'),Path('requirements-reference-cnn.txt'),
               Path('tests/test_cnn_improve.py'),Path('scripts/run_cnn_improvement.py'),
               Path('scripts/cnn_improvement_guard.py'),Path('scripts/audit_cnn_improvement.py'),
               Path('scripts/verify_cnn_improvement.py'),
               Path('scripts/prepare_cnn_improvement.py'),
               Path('docs/experiments/cnn-generalization-20261126/protocol.md')]
    members=[(p,str(p)) for p in source]
    members += [(root/name,'data/'+name) for name in [*data['files'],'dataset.json','data-audit.json']]
    members += [(reference,'reference.npz')]
    stamp=dict(commit=subprocess.check_output(['git','rev-parse','HEAD']).decode().strip(),
               files={name:digest(p) for p,name in members})
    with tarfile.open(output,'w:gz',compresslevel=1) as archive:
        for p,name in members:
            archive.add(p,arcname=name,recursive=False)
        payload=(json.dumps(stamp,indent=2)+'\n').encode()
        member=tarfile.TarInfo('source-revision.json')
        member.size=len(payload)
        archive.addfile(member,io.BytesIO(payload))
    return dict(path=str(output),sha256=digest(output),bytes=output.stat().st_size,
                source_commit=stamp['commit'],members=len(members))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',required=True)
    p.add_argument('--reference',required=True)
    p.add_argument('--output',required=True)
    a=p.parse_args()
    print(json.dumps(package(a.root,a.reference,a.output)))
