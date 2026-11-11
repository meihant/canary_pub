"""Pin and download a bounded SmolTalk2 SFT pilot pool, plus domain metadata."""
from portable_paths import portable_text
import hashlib
import json
from pathlib import Path
import urllib.request

ROOT = Path(portable_text('__CANARY_WORK__/datasets/canary_local'))
SPLITS = ['OpenThoughts3_1.2M_think', 'multi_turn_reasoning_if_think',
          'smoltalk_systemchats_Qwen3_32B_think', 'smoltalk_everyday_convs_reasoning_Qwen3_32B_think']


def fetch_json(url):
    return json.load(urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent':'comb-jellies-research'}), timeout=120))


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    spec_path = ROOT/'download_spec.json'
    if spec_path.exists(): spec = json.loads(spec_path.read_text())
    else:
        spec = {}
        for key, repo in [('smoltalk','HuggingFaceTB/smoltalk2'), ('domains','open-thoughts/OpenThoughts3-1.2M')]:
            info = fetch_json('https://huggingface.co/api/datasets/'+repo)
            names = sorted(r['rfilename'] for r in info['siblings'])
            if key == 'smoltalk':
                selected = []
                for split in SPLITS:
                    files = [n for n in names if n.startswith('SFT/'+split+'-') and n.endswith('.parquet')]
                    assert files
                    selected += files[:1] if split.startswith('OpenThoughts') else files
            else:
                selected = [n for n in names if n.startswith('data/train-') and n.endswith('.parquet')][:2]
            spec[key] = dict(repo=repo, revision=info['sha'], files=selected+['README.md'])
        spec_path.write_text(json.dumps(spec, indent=2)+'\n')
    manifest = ROOT/'manifest.json'
    if manifest.exists():
        data = json.loads(manifest.read_text())
        for item in data['files']:
            with open(item['path'],'rb') as f:
                digest=hashlib.file_digest(f,'sha256').hexdigest()
            assert digest==item['sha256']
        print('Verified pinned source files',flush=True);return
    files = []
    for key, source in spec.items():
        for name in source['files']:
            dest = ROOT/key/name; dest.parent.mkdir(parents=True, exist_ok=True)
            receipt = dest.with_suffix(dest.suffix+'.download.json')
            url = f'https://huggingface.co/datasets/{source["repo"]}/resolve/{source["revision"]}/{name}'
            if not dest.exists() or not receipt.exists():
                req = urllib.request.Request(url, headers={'User-Agent':'comb-jellies-research'})
                digest=hashlib.sha256(); size=0; temp=dest.with_suffix(dest.suffix+'.partial')
                with urllib.request.urlopen(req,timeout=180) as response, temp.open('wb') as stream:
                    while True:
                        chunk=response.read(4*1024*1024)
                        if not chunk:break
                        digest.update(chunk);stream.write(chunk);size+=len(chunk)
                temp.replace(dest)
                item=dict(path=str(dest),url=url,sha256=digest.hexdigest(),bytes=size)
                receipt.write_text(json.dumps(item,indent=2)+'\n')
                print(json.dumps(dict(event='downloaded',file=name,bytes=size)),flush=True)
            item=json.loads(receipt.read_text());assert item['url']==url
            files.append(item)
    manifest.write_text(json.dumps(dict(sources=spec,files=files,
        pool_scope='first SmolTalk2 OpenThoughts SFT shard with matching first two upstream shards; all three selected instruction shards; shuffle within this bounded pilot pool'),indent=2)+'\n')


if __name__=='__main__':main()
