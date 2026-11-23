import os,sys,json,base64,requests
B=os.environ['IMAGE_API_BASE_URL'].rstrip('/'); K=os.environ['IMAGE_API_KEY']
H={'Authorization':'Bearer '+K,'x-api-key':K,'User-Agent':'research-client/1.0'}
out, prompt_file, *imgs = sys.argv[1:]
prompt=open(prompt_file).read()
files=[('image[]',(os.path.basename(p),open(p,'rb'),'image/png')) for p in imgs]
data={'model':'openai/gpt-image-2','prompt':prompt,'size':os.environ.get('SIZE','1536x1024'),'quality':os.environ.get('QUALITY','high'),'n':'1'}
r=requests.post(B+'/v1/images/edits',headers=H,data=data,files=files,timeout=600)
try: d=r.json()
except Exception: print(r.status_code, r.text[:300]); sys.exit(1)
if 'data' not in d: print(r.status_code, str(d)[:400]); sys.exit(1)
open(out,'wb').write(base64.b64decode(d['data'][0]['b64_json'])); print('saved',out)
