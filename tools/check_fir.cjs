'use strict';
const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict');
for(const path of ['src/snow/tree-modes.js','src/snow/canopy.js','labs/weather3d/rain-pines.js'])
  vm.runInThisContext(fs.readFileSync(__dirname+'/../'+path,'utf8'));
const obs=[[.945,.909],[.960,.769],[1.010,.724],[1.310,.719],[1.360,.701],[1.470,.649]];
for(const mode of ['old','mass','shape','both']){
 const mesh=rainPines(true,mode==='both'),S=mesh.shoots,branches=S.filter(s=>s.beam);
 if(mode==='shape'||mode==='mass')for(const b of branches){
   const twigs=S.filter(q=>q.parentShoot===b).map(q=>[q.f,Math.hypot(...q.end.map((v,i)=>v-q.start[i]))]);
   b.beam=firBranch(b.length,twigs,b.radius,mode==='shape',mode==='mass');
 }
 if(mode==='both'){
   const original=rainPines(true,false).shoots;
   for(const b of branches){
     const prior=original.find(q=>q.id===b.id);
     assert(Math.abs(b.length-prior.length)<1e-9);
     if(b.length<=1.47)assert(Math.abs(b.beam.mass-prior.beam.mass)<1e-8);
   }
 }
 const model=treeModes(pineRoots,S,true),wind=new Float32Array(400);
 const results=obs.map(([L,ref])=>{
   const b=branches.slice().sort((a,b)=>Math.abs(a.length-L)-Math.abs(b.length-L))[0];
   const q=new Float32Array(400),j=4*b.id,crossings=[];
   q[j]=.01;
   model.foliage.fill(0);
   for(let n=0;n<450&&crossings.length<3;n++){
     const prev=q[j];model.step(q,wind);
     if(prev>0&&q[j]<=0)crossings.push((n+prev/(prev-q[j]))/30);
   }
   assert.equal(crossings.length,3);
   return 2/(crossings[2]-crossings[0]);
 });
 const mae=n=>results.reduce((a,v,i)=>a+(i>=6-n?Math.abs(v-obs[i][1]):0),0)/n;
 const twigs=Array.from({length:18},(_,i)=>[.15+.84*(i+.5)/18,.38]);
 const b=mode==='old'?pineBranch(2,twigs):firBranch(2,twigs,pineRadius(2),mode!=='mass',mode!=='shape');
 if(mode==='both'){
   const branch={id:1,tree:0,start:[0,2,0],end:[2,2,0],radius:firBase(2),y:2,f:0,g:1,beam:firBranch(2,twigs)};
   const canopy=createCanopySnow([branch],0);
   canopy.limbs[0].kg=4;
   for(let n=0;n<900;n++)canopy.update(1/30,n/30,new Float32Array(8),(x,y,z,w)=>w.fill(0),()=>{},()=>.5);
   const sag=canopy.limbs[0].sag;
   console.log('calibrated sag',sag);
   assert(sag>.75&&sag<.80&&mae(3)<.2);
 }
 console.log(mode,results.map(x=>x.toFixed(3)).join(' '),mae(3),mae(6),'sag',4*9.81*b.s1/b.k);
}
