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
let coupledError=0;
const candidates=mesh.shoots.filter(s=>s.beam);
for(const [L,ref] of points){
  const b=candidates.slice().sort((a,b)=>Math.abs(a.length-L)-Math.abs(b.length-L))[0];
  const q=new Float32Array(400),j=4*b.id,crossings=[];
  q[j]=.01;
  for(let n=0;n<450&&crossings.length<3;n++){
    const prev=q[j];
    model.step(q,new Float32Array(400));
    if(prev>0&&q[j]<=0)crossings.push((n+prev/(prev-q[j]))/30);
  }
  assert.equal(crossings.length,3);
  const hz=2/(crossings[2]-crossings[0]);
  console.log('coupled',b.id,b.length.toFixed(3),hz.toFixed(3));
  coupledError+=Math.abs(hz-ref);
}
console.log('coupled MAE',coupledError/points.length);
assert(error/6<.3&&test(2,4)>.75&&test(2,4)<.80);
