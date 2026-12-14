"""Plan a local dry-vocal RVC audition; only --run loads the future voice model."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import subprocess
import sys

lab=Path(__file__).resolve().parent
repo=lab/'vendor/RVC'
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--model',type=Path,required=True)
parser.add_argument('--input',type=Path,required=True)
parser.add_argument('--index',type=Path)
parser.add_argument('--index-rate',type=float,default=0.3)
parser.add_argument('--output',type=Path)
parser.add_argument('--run',action='store_true')
args=parser.parse_args()
if not 0<=args.index_rate<=1:parser.error('index-rate must be between 0 and 1')
stamp=datetime.now().strftime('%Y%m%d-%H%M%S')
output=(args.output or lab/'artifacts'/('trial-'+stamp+'.wav')).resolve()
rate=args.index_rate if args.index else 0.0
command=[sys.executable,str(repo/'infer/cli.py'),'--model',str(args.model.resolve()),'--input',str(args.input.resolve()),'--output',str(output),'--speaker-id','0','--pitch','0','--f0-method','rmvpe','--index-rate',str(rate),'--resample-sr','0','--rms-mix-rate','1.0','--protect','0.33','--format','wav']
if args.index:command.extend(['--index',str(args.index.resolve())])
print(subprocess.list2cmdline(command),flush=True)
print('Run requested:',args.run,'; dry vocals only; no accompaniment mixing.',flush=True)
if not args.run:raise SystemExit(0)
for path in [args.model,args.input,repo/'assets/rmvpe/rmvpe.pt',repo/'assets/hubert_base/config.json',repo/'assets/hubert_base/preprocessor_config.json',repo/'assets/hubert_base/pytorch_model.bin']+([args.index] if args.index else []):
    if not path.is_file():raise SystemExit('Missing required file: '+str(path))
if output.exists():raise SystemExit('Refusing overwrite: '+str(output))
output.parent.mkdir(parents=True,exist_ok=True)
plan={'argv':command,'input':str(args.input.resolve()),'model':str(args.model.resolve()),'index_rate':rate,'pitch_semitones':0,'f0_method':'rmvpe','mix_accompaniment':False}
output.with_suffix('.plan.json').write_text(json.dumps(plan,ensure_ascii=False,indent=2),encoding='utf-8')
result=subprocess.run(command,cwd=repo)
if result.returncode:raise SystemExit(result.returncode)
import numpy as np,soundfile as sf
x,sr=sf.read(output)
report={'seconds':len(x)/sr,'sample_rate':sr,'finite':bool(np.isfinite(x).all()),'peak':float(np.max(np.abs(x)))}
output.with_suffix('.validation.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
print(report,flush=True)
if not report['finite'] or report['peak']==0:raise SystemExit('Output validation failed.')
