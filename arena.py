"""Repeated seeded duplicate round robins using the unmodified official engine."""
import argparse,csv,hashlib,itertools,json,statistics,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'upstream'))
import engine
from launchers import HostLauncher,ContainerLauncher

def rank(names,rows):
 table={n:dict(bot=n,wins=0,losses=0,ties=0,net=0) for n in names}
 for a,b in itertools.combinations(names,2):
  score=sum(r['net_a'] for r in rows if r['a']==a and r['b']==b)
  table[a]['net']+=score; table[b]['net']-=score
  table[a]['wins' if score>0 else 'losses' if score<0 else 'ties']+=1
  table[b]['wins' if score<0 else 'losses' if score>0 else 'ties']+=1
 return sorted(table.values(),key=lambda r:(-r['wins'],-r['net']))

def main():
 p=argparse.ArgumentParser(); p.add_argument('--bots',nargs='+',default=['fold','calling_station','rule_book','monte_carlo','frontier','frontier_frozen','frontier_numpy']); p.add_argument('--hands',type=int,default=3000); p.add_argument('--repeats',type=int,default=3); p.add_argument('--seed',default='evaluation-2026'); p.add_argument('--out',type=Path,default=ROOT/'results'); p.add_argument('--sandbox',choices=['docker','podman']); p.add_argument('--image',default='pokerlab'); a=p.parse_args()
 if a.hands<1 or a.repeats<1 or len(a.bots)<2 or len(set(a.bots))!=len(a.bots): p.error('Require positive hands/repeats and at least two unique bots')
 for n in a.bots:
  if Path(n).name!=n or not (ROOT/'bots'/n/'player.py').is_file(): p.error('Unknown bot: '+n)
 a.out.mkdir(parents=True,exist_ok=True); rows=[]; games=[]
 for left,right in itertools.combinations(a.bots,2):
  pair=[]
  for repeat in range(a.repeats):
   seed=hashlib.sha256(f'{a.seed}:{repeat}'.encode()).hexdigest(); score=0; valid=True
   for swap in range(2):
    names=[left,right] if not swap else [right,left]; folder=a.out/f'{left}_vs_{right}'/str(repeat)/str(swap)
    launcher=ContainerLauncher(runtime=a.sandbox,image=a.image,game_id=f'lab-{repeat}-{swap}') if a.sandbox else HostLauncher()
    # Container mode uses the organizer's Unix-socket setup.
    import tempfile,os,shutil
    socket_dir=tempfile.mkdtemp(prefix='pb-') if a.sandbox else None
    if socket_dir: os.chmod(socket_dir,0o755)
    try:
     game=engine.Game(*[(n,str(ROOT/'bots'/n)) for n in names],num_rounds=a.hands,seed=seed,official=True,launcher=launcher,socket_dir=socket_dir,log_dir=str(folder),quiet=True).run()
    finally:
     if socket_dir: shutil.rmtree(socket_dir,ignore_errors=True)
    games.append(game)
    for v in game['players']:
     ev=v['events']; valid &= bool(ev['connected']) and not any(ev.get(k) for k in ['disconnected','ran_out_of_time','illegal','misformatted'])
     if v['name']==left: score+=v['bankroll']
   row=dict(a=left,b=right,repeat=repeat,seed=seed,net_a=score,bb_per_100=score/(2*a.hands)*50,valid=bool(valid)); rows.append(row); pair.append(row)
   (a.out/'games.json').write_text(json.dumps(games,indent=2)); (a.out/'matchups.json').write_text(json.dumps(rows,indent=2))
   print(f'{left} vs {right} seed {repeat}: {score:+} chips; valid={valid}',flush=True)
  values=[r['bb_per_100'] for r in pair]; print('  mean bb/100:',round(statistics.mean(values),2),'seed SE:',round(statistics.stdev(values)/len(values)**.5,2) if len(values)>1 else 'needs multiple seeds',flush=True)
 standings=rank(a.bots,rows)
 with (a.out/'standings.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=['bot','wins','losses','ties','net']); w.writeheader(); w.writerows(standings)
 (a.out/'summary.json').write_text(json.dumps({'hands':a.hands,'repeats':a.repeats,'seed':a.seed,'all_valid':all(r['valid'] for r in rows),'standings':standings},indent=2))
 print(json.dumps(standings,indent=2))
 if not all(r['valid'] for r in rows): raise SystemExit('INVALID RUN: inspect games.json and bot logs; standings are diagnostic only')
if __name__=='__main__': main()
