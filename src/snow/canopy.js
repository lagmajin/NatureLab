'use strict';

// World metres, positive Y up. Each joint carries one snow reservoir.
// Twig capsules are binned anew from the current spring pose each tick.
// Equivalent distributed-load spring. Reference: 2 m spruce, 4 kg, 75–80 cm.
function snowSpring(length){return 4*9.81*.6/.775*(2/Math.max(.45,length))**3;}
function createCanopySnow(shoots,initialCover=.55,{tempC=-2,wetness=.2}={}){
  const warm=Math.max(0,Math.min(1,(tempC+4.2)/4.2));
  const adhesion=.34+.45*warm+.2*wetness;
  const thaw=Math.max(0,tempC);
  const stick=adhesion/(1+.4*thaw);
  const limbs=[],byID=new Map(),bins=new Map(),wind=[0,0,0];
  for(const s of shoots){
    if(!byID.has(s.id)){
      const length=Math.hypot(...s.end.map((v,i)=>v-s.start[i]));
      const cap=2*length*(.68+.32*adhesion);
      const limb={id:s.id,length,cap,water:0,kg:initialCover*cap*(.71+.28*Math.sin(s.id*39.71)),
        sag:0,rate:0,lock:0,twigs:[],vx:0,vz:0};
      byID.set(s.id,limb);limbs.push(limb);
    }
    byID.get(s.id).twigs.push({...s,source:s,a:[0,0,0],b:[0,0,0]});
  }
  const sum=()=>limbs.reduce((s,b)=>s+b.kg,0);
  const initial=sum();
  let melted=0,dripped=0,drips=0;
  let captured=0,shed=0,events=0,maxSag=0,lastShed=0;
  const key=(x,y,z)=>x+4096*(y+4096*z);
  function update(dt,t,state,sample,emit,random,drip){
    bins.clear();lastShed=0;
    for(const l of limbs){
      const i=l.id*4,main=l.twigs[0],root=main.tree*4;
      main.twist=main.source.twist;main.axis=main.source.axis;
      const sx=state[root],sz=state[root+1],x=state[i],z=state[i+1];
      const h=main.y*.1,bend=h*h*(2.4-1.4*h);
      const acc=Math.hypot(state[i+2]-l.vx,state[i+3]-l.vz)/dt;
      l.vx=state[i+2];l.vz=state[i+3];
      // Equivalent damped bending mode with a distributed gravitational load.
      const beam=main.beam,stiffness=beam?.k??snowSpring(l.length);
      const mass=l.kg+l.water;
      const target=Math.min(.45*l.length,mass*9.81*(beam?.s1??.6)/stiffness);
      const omega=Math.sqrt(stiffness/((beam?.m2??.25)+(beam?.s2??.45)*mass));
      const steps=beam?Math.max(4,Math.ceil(dt*omega*3)):1;
      const sub=dt/steps;
      for(let n=0;n<steps;n++){
        l.rate=(l.rate+sub*omega*omega*(target-l.sag))/(1+sub*.64*omega);
        l.sag+=sub*l.rate;
      }maxSag=Math.max(maxSag,l.sag);
      const len=Math.hypot(x,z);
      const dy=.035*Math.sin(l.id*3.7+t*6)*Math.min(1,len*5)-.42*len-l.sag;
      function pose(dst,p,w){
        if(main.twist)p=twistPoint(p,main,w);
        dst[0]=p[0]+sx*bend+w*x;
        dst[1]=p[1]-.065*(sx*sx+sz*sz)*h**3+w*dy;
        dst[2]=p[2]+sz*bend+w*z;
      }
      for(const s of l.twigs){
        pose(s.a,s.start,s.f);pose(s.b,s.end,s.g);
        const a=s.a,b=s.b,r=s.radius+.018*l.kg/l.cap;
        s.r=r;
        for(let u=Math.floor(2*(Math.min(a[0],b[0])-r));u<=2*(Math.max(a[0],b[0])+r);u++)
        for(let v=Math.floor(2*(Math.min(a[1],b[1])-r));v<=2*(Math.max(a[1],b[1])+r);v++)
        for(let w=Math.floor(2*(Math.min(a[2],b[2])-r));w<=2*(Math.max(a[2],b[2])+r);w++){
          const k=key(u,v,w);
          if(!bins.has(k))bins.set(k,[]);
          bins.get(k).push(s);
        }
      }
      sample(...main.b,wind);
      const speed=Math.hypot(...wind),load=l.kg/l.cap;
      // Isothermal snow at 0 C. Effective exposed area and heat exchange
      // are approximations. Keep retained film on the branch until detachment.
      if(drip&&thaw>0){
        const watts=(10+4*speed)*thaw*.24*l.length*Math.min(1,load*5);
        const dm=Math.min(l.kg,dt*watts/334000);
        l.kg-=dm;l.water+=dm;melted+=dm;
        const drop=.000021*(1+.32*Math.sin(l.id*7));
        while(l.water>=drop){
          let tip=main.b;
          for(const s of l.twigs)if(s.b[1]<tip[1])tip=s.b;
          l.water-=drop;dripped+=drop;drips++;
          drip(tip,drop,l.vx,l.vz);
        }
      }
      // Wind onset from Tokamachi cedar; instantaneous release hazard is illustrative.
      const windExcess=Math.max(0,speed-.8);
      const hazard=.039*windExcess**2*(.35+load)*(1+.055*Math.min(24,acc))
        /(1+1.7*wetness)+.12*thaw*(.5+wetness);
      l.lock-=dt;
      if(l.lock>0||load<.005||random()>=-Math.expm1(-hazard*dt))continue;
      const kg=l.kg*(.19+.41*random());
      l.kg-=kg;shed+=kg;lastShed+=kg;events++;l.lock=.55+random();
      const n=Math.ceil(kg/.0018);
      for(let j=0;j<n;j++){
        const s=l.twigs[Math.floor(random()*l.twigs.length)],f=random();
        const p=s.a.map((v,k)=>v+f*(s.b[k]-v));
        emit(p,kg/n,.22*wind[0]+l.vx*s.g,.22*wind[2]+l.vz*s.g);
      }
    }
  }
  function intercept(p,x0,y0,z0,random){
    const dx=p.x-x0,dy=-p.y-y0,dz=p.z-z0;
    const n=Math.max(1,Math.ceil(Math.max(Math.abs(dx),Math.abs(dy),Math.abs(dz))/.07));
    for(let j=1;j<=n;j++){
      const x=x0+dx*j/n,y=y0+dy*j/n,z=z0+dz*j/n;
      const near=bins.get(key(Math.floor(2*x),Math.floor(2*y),Math.floor(2*z)));
      if(!near)continue;
      for(const s of near){
        const a=s.a,b=s.b,u=b[0]-a[0],v=b[1]-a[1],w=b[2]-a[2];
        const f=Math.max(0,Math.min(1,((x-a[0])*u+(y-a[1])*v+(z-a[2])*w)/(u*u+v*v+w*w)));
        if((x-a[0]-u*f)**2+(y-a[1]-v*f)**2+(z-a[2]-w*f)**2>s.r*s.r)continue;
        const l=byID.get(s.id);
        if(l.kg+p.kg>l.cap)continue;
        if(random()>stick*(1-l.kg/l.cap))return false;
        l.kg+=p.kg;captured+=p.kg;return true;
      }
    }
    return false;
  }
  return {initial,limbs,update,intercept,get lastShed(){return lastShed;},
    budget:()=>({tempC,wetness,stick,melted,dripped,drips,filmKg:limbs.reduce((a,l)=>a+l.water,0),initialBranchKg:initial,branchKg:sum(),captured,shed,events,maxSag})};
}
