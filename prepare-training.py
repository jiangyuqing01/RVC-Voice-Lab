"""Prepare an existing extracted RVC v2/40k experiment; train only with --run."""
import argparse
import json
import os
import random
import runpy
import sys
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--experiment', required=True)
parser.add_argument('--epochs', type=int, default=5)
parser.add_argument('--batch-size', type=int, default=1)
parser.add_argument('--save-every', type=int, default=5)
parser.add_argument('--run', action='store_true')
args = parser.parse_args()
if not args.experiment or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in args.experiment):
    parser.error('Use an ASCII experiment name containing only letters, numbers, _ or -.')
if min(args.epochs,args.batch_size,args.save_every) < 1:
    parser.error('epochs, batch-size and save-every must be positive.')
lab = Path(__file__).resolve().parent
repo = lab / 'vendor/RVC'
exp = repo / 'logs' / args.experiment
if not exp.is_dir():
    raise SystemExit('Experiment not found; complete preprocess/extraction first: '+str(exp))
required = [repo/'assets/pretrained_v2/f0G40k.pth',repo/'assets/pretrained_v2/f0D40k.pth']
for directory in ['0_gt_wavs','3_feature768','2a_f0','2b-f0nsf']:
    if not (exp/directory).is_dir():
        raise SystemExit('Missing extracted directory: '+str(exp/directory))
rows=[]
missing=[]
for wav in sorted((exp/'0_gt_wavs').glob('*.wav')):
    key=wav.stem
    paths=[wav,exp/'3_feature768'/(key+'.npy'),exp/'2a_f0'/(key+'.wav.npy'),exp/'2b-f0nsf'/(key+'.wav.npy')]
    if not all(p.is_file() for p in paths):
        missing.append(key)
        continue
    rows.append('|'.join(p.as_posix() for p in paths)+'|0')
if missing:
    raise SystemExit('Incomplete features for '+str(len(missing))+' WAVs; examples: '+', '.join(missing[:5]))
if not rows:
    raise SystemExit('No matched training rows.')
mute=[repo/'logs/mute/0_gt_wavs/mute40k.wav',repo/'logs/mute/3_feature768/mute.npy',repo/'logs/mute/2a_f0/mute.wav.npy',repo/'logs/mute/2b-f0nsf/mute.wav.npy']
required.extend(mute)
for p in required:
    if not p.is_file():
        raise SystemExit('Missing required model/mute file: '+str(p))
rows.extend(['|'.join(p.as_posix() for p in mute)+'|0']*2)
random.Random(1234).shuffle(rows)
config_path=exp/'config.json'
if config_path.exists():
    config=json.loads(config_path.read_text(encoding='utf-8-sig'))
else:
    config=json.loads((repo/'configs/v1/40k.json').read_text(encoding='utf-8'))
if config['data']['sampling_rate'] != 40000:
    raise SystemExit('Existing experiment is not 40k; choose a new name.')
config['train']['batch_size']=args.batch_size
# Retain upstream architecture and 12800 sample segment size for base-model compatibility.
config_path.write_text(json.dumps(config,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
(exp/'filelist.txt').write_text('\n'.join(rows)+'\n',encoding='utf-8')
command=['train/train.py','-e',args.experiment,'-sr','40k','-f0','1','-bs',str(args.batch_size),'-g','0','-te',str(args.epochs),'-se',str(args.save_every),'-pg','assets/pretrained_v2/f0G40k.pth','-pd','assets/pretrained_v2/f0D40k.pth','-l','1','-c','0','-sw','1','-v','v2']
(exp/'training-plan.json').write_text(json.dumps({'command':command,'rows_including_mute':len(rows),'workers':0,'gpu_cache':False,'run_requested':args.run},indent=2),encoding='utf-8')
print('Prepared',len(rows),'rows; training requested:',args.run,flush=True)
print(' '.join(command),flush=True)
if not args.run:
    raise SystemExit(0)
os.environ['CUDA_VISIBLE_DEVICES']='0'
import torch
if not torch.cuda.is_available():
    raise SystemExit('CUDA unavailable; refusing accidental CPU training.')
# Upstream uses 4 workers + prefetch_factor=8. Limit RAM use in this wrapper only.
original_loader=torch.utils.data.DataLoader
def low_memory_loader(*a,**kw):
    kw['num_workers']=0
    kw['persistent_workers']=False
    kw.pop('prefetch_factor',None)
    return original_loader(*a,**kw)
torch.utils.data.DataLoader=low_memory_loader
os.chdir(repo)
(repo/'assets/weights').mkdir(parents=True,exist_ok=True)
sys.path.insert(0,str(repo))
sys.argv=command
runpy.run_path(str(repo/'train/train.py'),run_name='__main__')
