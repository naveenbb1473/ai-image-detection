"""Run python web/build.py from repository root, then deploy the printed temporary directory with vercel --prod. Keep generated server code out of public Git."""
import base64
from pathlib import Path
import shutil
import tempfile
from zipfile import ZipFile

source = Path(__file__).parent
with ZipFile(source.parent / 'checkpoints/best_model.pth') as archive:
    prefix = next(name[:-8] for name in archive.namelist() if name.endswith('data.pkl'))
    parts = [archive.read(f'{prefix}data/{i}') for i in range(4)]
if [len(p) for p in parts] != [393216,1024,2048,8]:
    raise ValueError('Expected DINOv2 MLP classifier')
weights = base64.b64encode(b''.join(parts)).decode()
handler = r"""const raw=Buffer.from('WEIGHTS','base64');
const params=new Float32Array(raw.buffer,raw.byteOffset,raw.length/4);
const head=[params.subarray(0,98304),params.subarray(98304,98560),params.subarray(98560,99072),params.subarray(99072)];
function dense(x,w,b){return b.map((v,i)=>{for(let j=0;j<x.length;j++)v+=w[i*x.length+j]*x[j];return v})}
function predict(x,[w,b,v,c]){
 let y=dense(x,w,b);if(v)y=dense(y.map(t=>Math.max(t,0)),v,c);
 let a=1/(1+Math.exp(y[0]-y[1]));if(!Number.isFinite(a))throw Error('Invalid checkpoint values.');
 return (a>.5?'AI-generated':'Real')+' · AI score '+(100*a).toFixed(1)+'% · Real score '+(100-100*a).toFixed(1)+'%';
}

module.exports=(req,res)=>{
 if(req.method==='GET')return res.json({model:'DINOv2 MLP',ready:params.length===99074});
 const x=req.body?.features;
 if(req.method!=='POST'||!Array.isArray(x)||x.length!==384||!x.every(t=>Number.isFinite(t)&&Math.abs(t)<10000))return res.status(400).json({error:'Expected 384 image features'});
 res.json({prediction:predict(x,head)});
};"""
out = Path(tempfile.mkdtemp(prefix='ai-image-detection-'))
(out / 'api').mkdir()
(out / 'api/classify.js').write_text(handler.replace('WEIGHTS', weights), encoding='utf-8')
shutil.copyfile(source / 'index.html', out / 'index.html')
print(out)
