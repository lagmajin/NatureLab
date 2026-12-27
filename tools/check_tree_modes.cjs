'use strict';
const vm=require('node:vm'),fs=require('node:fs'),assert=require('node:assert/strict');
for(const path of ['src/snow/tree-modes.js','src/snow/canopy.js','labs/weather3d/rain-pines.js'])
  vm.runInThisContext(fs.readFileSync(__dirname+'/../'+path,'utf8'));
const points=[[.945,.909],[.960,.769],[1.010,.724],[1.310,.719],[1.360,.701],[1.470,.649]];
const sample=L=>pineBranch(L,Array.from({length:18},(_,i)=>[.15+.84*(i+.5)/18,.38]));
const mesh=rainPines(),model=treeModes(pineRoots,mesh.shoots);
function test(L,kg){
  const b=sample(L),s={id:1,tree:0,start:[0,2,0],end:[L,2,0],radius:.02,y:2,f:0,g:1,beam:b};
  const c=createCanopySnow([s],0),l=c.limbs[0],times=[];
  l.kg=kg;l.sag=.01;
  for(let n=0;n<600;n++){
    const a=l.sag;
    c.update(1/30,n/30,new Float32Array(8),(x,y,z,w)=>w.fill(0),()=>{},()=>.5);
    if(a>0&&l.sag<=0)times.push((n+a/(a-l.sag))/30);
  }
  return kg?l.sag:(times.length-1)/(times.at(-1)-times[0]);
}
let error=0;
for(const [L,ref] of points){
  const pred=test(L,0);
  console.log(L,ref,pred.toFixed(3));error+=Math.abs(pred-ref);
}
console.log('MAE',error/6,'sag',test(2,4));
const wind=new Float32Array(400),state=new Float32Array(400);
state[16]=.12;
model.step(state,wind);
assert(Math.abs(state[0])>0&&state[4]===0);
for(let i=0;i<400;i+=4)wind[i]=wind[i+2]=18;
for(let j=0;j<300;j++)model.step(state,wind);
assert(state.every(Number.isFinite));
console.log('18 m/s',Math.max(...state),state[0],state[12]);
// Excite one of the actual forest branches nearest each measured length.
// Measure the first two periods to limit contamination from late trunk modes.
const rms=[];
for(const enabled of [false,true]){
const dynamic=treeModes(pineRoots,mesh.shoots,enabled);
let coupledError=0,longError=0;
const candidates=mesh.shoots.filter(s=>s.beam);
for(const [L,ref] of points){
  const b=candidates.slice().sort((a,b)=>Math.abs(a.length-L)-Math.abs(b.length-L))[0];
  const q=new Float32Array(400),j=4*b.id,crossings=[];
  q[j]=.01;
  for(let n=0;n<450&&crossings.length<3;n++){
    const prev=q[j];
    dynamic.step(q,new Float32Array(400));
    if(prev>0&&q[j]<=0)crossings.push((n+prev/(prev-q[j]))/30);
  }
  assert.equal(crossings.length,3);
  const hz=2/(crossings[2]-crossings[0]);
  console.log(enabled?'aero':'beam',b.id,b.length.toFixed(3),hz.toFixed(6));
  if(L>=1.3)longError+=Math.abs(hz-ref);
  coupledError+=Math.abs(hz-ref);
}
console.log('coupled MAE',coupledError/points.length,'long',longError/3);
const gust=new Float32Array(400),x=new Float32Array(400);
for(let i=0;i<400;i+=4)gust[i]=gust[i+2]=20;
for(let n=0;n<90;n++)dynamic.step(x,gust);
console.log('20m/s',dynamic.stats);
const closure=dynamic.stats.maxClosure;
if(enabled){
  // Instantaneous relative velocity includes the moving crown.
  assert(closure>.75&&closure<1&&dynamic.stats.maxTwist>.001);
  const fixed=new Float32Array(400);
  for(let n=0;n<90;n++){fixed.fill(0);dynamic.step(fixed,gust);}
  assert(Math.abs(dynamic.foliage[4*76+1]-.8)<.001);
  assert(dynamic.foliage.every(Number.isFinite));
}
gust.fill(0);
for(let n=0;n<180;n++)dynamic.step(x,gust);
if(enabled)assert(dynamic.foliage[4*76+1]<.05);
const release=new Float32Array(400);
release[4*76]=.25;
let sum=0;
for(let n=0;n<60;n++){
  dynamic.step(release,gust);
  sum+=release[4*76+2]**2;
}
rms.push(Math.sqrt(sum/60));
console.log('2s rms velocity',rms.at(-1));
}
assert(rms[1]<rms[0]);
const shoot=mesh.shoots.find(s=>s.id===76&&s.beam);
shoot.twist=.7;
const tip=twistPoint(shoot.end,shoot,1);
assert(Math.hypot(...tip.map((x,i)=>x-shoot.end[i]))<1e-8);
assert(error/6<.3&&test(2,4)>.75&&test(2,4)<.80);
