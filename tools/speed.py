"""Speeds at each context size: reading the stretch up to there, then writing with the drafter and without.

- Reads TensorFold's own source, so run scripts/prepare.sh first.
- Usage: python3 tools/speed.py PORT 32000,128000,256000,512000,1000000
"""
import json,sys,time,glob,hashlib,urllib.request,os
P=sys.argv[1]; want=[int(x) for x in sys.argv[2].split(',')]; M='Hy4.1-flash'; K=os.path.expanduser('~/.hy41flash/tensorfold')
def post(path,b): return json.load(urllib.request.urlopen(urllib.request.Request(f'http://127.0.0.1:{P}{path}',json.dumps({'model':M,**b}).encode(),{'Content-Type':'application/json'}),timeout=14000))
tok=lambda t: post('/tokenize',{'prompt':t,'add_special_tokens':False})['tokens']
text=''.join(open(f,errors='ignore').read() for f in sorted(glob.glob(K+'/zig/src/families/hy4_flash/*.zig')+glob.glob(K+'/zig/src/server/*.zig'))+sorted(glob.glob(K+'/zig/src/core/**/*.zig',recursive=True)))
toks=tok(text[:max(want)*5]); base=post('/v1/chat/completions/render',{'messages':[{'role':'user','content':'X'}],'reasoning_effort':'none'})['prompt_token_ids']
head=base[:base.index(120039)+1]+tok('reasoning_effort:no_think'); tail=base[base.index(120025):]; x=tok('X'); k=len(tail)-1-tail[::-1].index(x[0])
secret=tok('The secret word is "marmalade". Remember it.\n\n'); before=0
def go(n,q,m,**kw):
    ids=head+tail[:k]+secret+toks[:n-100]+tok('\n\n'+q)+tail[k+1:]; t=time.time()
    o=post('/v1/completions',{'prompt':ids,'max_tokens':m,'temperature':0,**kw}); return o['choices'][0]['text'],o['tensorfold']['tokens_per_second'],time.time()-t,o['usage'].get('prompt_tokens_details',{}).get('cached_tokens') or 0,len(ids)
for n in want:
    s,r,dt,c,L=go(n,'What is the secret word given at the very start? One word.',4); print(f'{n} read {L-c} new tokens in {dt:.1f} s = {(L-c)/dt:.0f} tok/s, found it: {"marmalade" in s.lower()}',flush=True)
    for name,q,m in (('code','Write a complete Python class for an LRU cache with get, put, a size limit and a time-to-live per entry, with type hints. Code only.',300),('short','Name one function in the code above and say what it does, in two sentences.',120),('prose','In three paragraphs, what is this code for?',300)):
        a=go(n,q,m); b=go(n,q,m,draft=False); print(f'{n} {name}: drafter {a[1]:.1f}, without {b[1]:.1f} tok/s, same words {a[0]==b[0]}',flush=True)
