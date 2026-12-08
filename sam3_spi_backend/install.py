"""Fetch the pinned public Python backend and apply verified fundus compatibility."""
from pathlib import Path
import argparse,ast,concurrent.futures,hashlib,json,os,shutil,tempfile,textwrap,urllib.request
from sam3_spi_backend import VERSION,UPSTREAM_COMMIT
ROOT=Path(__file__).resolve().parents[1]
def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def _replace_definition(text,name,source):
    nodes=ast.parse(text).body
    for part in name.split('.'):
        node=next(n for n in nodes if getattr(n,'name',None)==part)
        nodes=getattr(node,'body',[])
    lines=text.splitlines(True)
    start=min([node.lineno]+[d.lineno for d in getattr(node,'decorator_list',[])])-1
    lines[start:node.end_lineno]=[textwrap.indent(source,' '*node.col_offset)+'\n']
    return ''.join(lines)
def apply_operations(text,operations):
    for op in operations:
        if op['op']=='replace_once':
            if text.count(op['old'])!=1:raise ValueError('Patch anchor mismatch')
            text=text.replace(op['old'],op['new'],1)
        elif op['op']=='replace_definition':text=_replace_definition(text,op['qualified_name'],op['source'])
        elif op['op']=='append':text+=op['source']
        else:raise ValueError('Unknown compatibility operation')
    return text

def _bundle_identity():
    names=['__init__.py','install.py','model.py','builder.py','metrics.py','trainer.py','patches.json','upstream_manifest.json']
    result={n:digest(Path(__file__).parent/n) for n in names}
    for n in ['LICENSE','THIRD_PARTY_NOTICES.md','third_party/SAM_LICENSE']:result[n]=digest(ROOT/n)
    return result
def _aliases():
    return {'sam3/sam3/model/prompt_ablation/__init__.py': '', 'sam3/sam3/model/prompt_ablation/model_builder_prompt_ablation.py': 'from sam3_spi_backend.builder import build_sam3_image_model_prompt_ablation\n', 'sam3/sam3/model/prompt_ablation/sam3_image_prompt_ablation.py': 'from sam3_spi_backend.model import Sam3ImagePromptAblation\n', 'sam3/sam3/train/loss/loss_fns_refuge_dcbr.py': 'from sam3_spi_backend.metrics import RefugeSegmentationMetricLoss\n'}

def _expected_files():
    manifest=json.loads((Path(__file__).parent/'upstream_manifest.json').read_text())
    patches=json.loads((Path(__file__).parent/'patches.json').read_text())
    expected={r['path']:r['sha256'] for r in manifest['files']}
    expected.update({r['path']:r['result_sha256'] for r in patches['files']})
    expected.update({n:hashlib.sha256(t.encode()).hexdigest() for n,t in _aliases().items()})
    expected['SAM_LICENSE']=digest(ROOT/'third_party/SAM_LICENSE')
    expected['COMPONENT_NOTICES.md']=digest(ROOT/'THIRD_PARTY_NOTICES.md')
    return expected

def verify_backend(destination):
    destination=Path(destination).expanduser().resolve()
    marker=destination/'sam3_spi_backend.json'
    if not marker.is_file():raise ValueError('Use python -m sam3_spi_backend.install to obtain the verified backend')
    record=json.loads(marker.read_text())
    if record.get('upstream_commit')!=UPSTREAM_COMMIT or record.get('compatibility_version')!=VERSION:
        raise ValueError('Backend version mismatch')
    if record.get('compatibility_sources')!=_bundle_identity():raise ValueError('Backend compatibility bundle changed; install into a new destination')
    expected_files=_expected_files()
    if record.get('installed_files')!=expected_files:raise ValueError('Installed file manifest does not match the public source/patch bundle')
    actual={str(p.relative_to(destination)) for p in destination.rglob('*') if p.is_file() and '__pycache__' not in p.parts}
    if actual!=set(expected_files)|{'sam3_spi_backend.json'}:raise ValueError('Unexpected files in the dedicated backend source directory')
    for name,expected in expected_files.items():
        path=destination/name
        if path.is_symlink() or not path.is_file() or digest(path)!=expected:raise ValueError('Backend file verification failed: '+name)
    return record

def install(destination):
    destination=Path(destination).expanduser().resolve()
    if destination==ROOT or destination.is_relative_to(ROOT):raise ValueError('Install the backend outside the source repository')
    if destination.exists():
        verify_backend(destination)
        return destination
    destination.parent.mkdir(parents=True,exist_ok=True)
    # Build in a sibling directory and publish the completed source tree atomically.
    temporary=Path(tempfile.mkdtemp(prefix='.sam3-spi-install-',dir=destination.parent))
    manifest=json.loads((Path(__file__).parent/'upstream_manifest.json').read_text())
    patches=json.loads((Path(__file__).parent/'patches.json').read_text())
    if manifest['commit']!=UPSTREAM_COMMIT or patches['upstream_commit']!=UPSTREAM_COMMIT:raise ValueError('Manifest version mismatch')
    def fetch(row):
        name=row['path'];rel=Path(name)
        if rel.is_absolute() or '..' in rel.parts:raise ValueError('Invalid source path')
        req=urllib.request.Request(f'https://raw.githubusercontent.com/debby-0527/SAM3-I/{UPSTREAM_COMMIT}/{name}',headers={'User-Agent':'sam3-spi-backend-installer'})
        with urllib.request.urlopen(req,timeout=45) as response:data=response.read(row['bytes']+1)
        if len(data)!=row['bytes'] or hashlib.sha256(data).hexdigest()!=row['sha256']:raise ValueError('Public source hash mismatch: '+name)
        path=temporary/rel;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(data)
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:list(pool.map(fetch,manifest['files']))
        for row in patches['files']:
            path=temporary/row['path']
            if digest(path)!=row['upstream_sha256']:raise ValueError('Patch requires the exact pinned public source: '+row['path'])
            text=apply_operations(path.read_text(),row['operations'])
            if hashlib.sha256(text.encode()).hexdigest()!=row['result_sha256']:raise ValueError('Patched source verification failed: '+row['path'])
            path.write_text(text)
        aliases=_aliases()
        for name,text in aliases.items():
            path=temporary/name;path.parent.mkdir(parents=True,exist_ok=True)
            if path.exists():raise ValueError('Unexpected existing compatibility module')
            path.write_text(text)
        shutil.copyfile(ROOT/'third_party/SAM_LICENSE',temporary/'SAM_LICENSE')
        shutil.copyfile(ROOT/'THIRD_PARTY_NOTICES.md',temporary/'COMPONENT_NOTICES.md')
        installed={str(p.relative_to(temporary)):digest(p) for p in temporary.rglob('*') if p.is_file()}
        record={'upstream_commit':UPSTREAM_COMMIT,'compatibility_version':VERSION,'compatibility_sources':_bundle_identity(),'installed_files':installed,'source':'https://github.com/debby-0527/SAM3-I','private_backend_required':False}
        (temporary/'sam3_spi_backend.json').write_text(json.dumps(record,indent=2)+'\n')
        temporary.rename(destination)
    except BaseException:
        shutil.rmtree(temporary)
        raise
    verify_backend(destination)
    return destination

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--destination',type=Path,required=True)
    parser.add_argument('--verify-only',action='store_true')
    args=parser.parse_args()
    if args.verify_only:verify_backend(args.destination)
    else:install(args.destination)
    print(json.dumps({'upstream_commit':UPSTREAM_COMMIT,'compatibility_version':VERSION,'status':'VERIFIED'}))
if __name__=='__main__':main()
