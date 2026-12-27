'use strict';
// SI, tapered Euler-Bernoulli beam reduced to its static tip-load mode.
// Samples are [fractional attachment distance, dry kg, snow collection weight].
function pineBeam(L,r0,r1,E,attachments=[],density=720){
  const N=64,dx=L/N,curve=[],wood=[];
  let y=0,slope=0;
  for(let j=0;j<N;j++){
    const u=(j+.5)/N,r=r0+(r1-r0)*u,I=Math.PI*r**4/4;
    const ds=(1-u)*L*dx/(E*I);
    curve.push(y+.5*dx*slope+.125*dx*ds);
    wood.push(Math.PI*r*r*dx*density);
    y+=dx*(slope+.5*ds);slope+=ds;
  }
  const shape=u=>u>=1?1:curve[Math.max(0,Math.floor(u*N))]/y;
  let mass=0,m1=0,m2=0,s1=0,s2=0,w=0;
  function add(m,q,a){
    mass+=m;m1+=m*q;m2+=m*q*q;
    s1+=a*q;s2+=a*q*q;w+=a;
  }
  wood.forEach((m,j)=>add(m,curve[j]/y,attachments.length?0:1));
  for(const [u,m,a] of attachments)add(m,shape(u),a);
  return {k:1/y,mass,m1,m2,s1:s1/w,s2:s2/w,shape};
}
function pineRadius(L){return .01645*(L/2)**1.15;}
function pineBranch(L,twigs,r=pineRadius(L)){
  const attachments=twigs.map(([u,len])=>{
    const wood=720*Math.PI*len*(.005**2+.005*.002+.002**2)/3;
    return [u,wood+.15*len,len];
  });
  return pineBeam(L,r,.30*r,2.4e9,attachments);
}
// Two horizontal components. Relative branch coordinates and trunk displacement
// share an arrowhead mass matrix. Eliminate branch velocities first.
// Torsion of a tapered circular shaft. Lateral twig offsets provide both
// inertia and a moment arm for distributed leaf drag.
// Spatz et al. (2007), figs 2–4. z is distance from the tip divided by L.
// Stop at the terminal shoot instead of extending a singular power law to zero.
// Outside the measured 1.47 m taper range blend to the separate
// 2 m / 4 kg reference load. Compliance scales as r^-4.
function firBase(L){
  const t=Math.max(0,Math.min(1,(L-1.47)/.53));
  return pineRadius(L)*(1+.0943*t*t*(3-2*t));
}
function firRadius(r,u){return r*Math.max(.055,1-u)**.716;}
function firBranch(L,twigs,r=firBase(L),profile=true,redistribute=true){
  const ref=pineBranch(L,twigs,r),N=64,h=L/N;
  const gamma=-.457*Math.min(1.37,Math.max(.23,L))-.848;
  const weights=[],compliance=[],mu=[];
  for(let i=0;i<N;i++){
    const x=(i+.5)/N,z=Math.max(.055,1-x);
    const radius=profile?firRadius(r,x):r*(1-.7*x);
    const E=2.4e9;
    compliance.push(4*h/(E*Math.PI*radius**4));
    weights.push(z**(2*.716+gamma));
    mu.push(Math.PI*radius*radius*720*h);
  }
  const sum=a=>a.reduce((x,y)=>x+y,0);
  const total=sum(weights);
  if(redistribute){
    for(let i=0;i<N;i++)mu[i]=ref.mass*weights[i]/total;
  }else{
    for(const [u,len] of twigs)mu[Math.min(N-1,Math.floor(u*N))]+=len*(.15+720*Math.PI*.000039/3);
    const scale=ref.mass/sum(mu);
    for(let i=0;i<N;i++)mu[i]*=scale;
  }
  // Inverse iteration. Backward shear/moment sweep, forward curvature sweep.
  let phi=weights.map((_,i)=>(i+.5)/N),lambda;
  for(let n=0;n<12;n++){
    let shear=0,moment=0,angle=0,y=0;
    const bend=[];
    for(let i=N-1;i>=0;i--){
      bend[i]=moment*compliance[i];
      shear+=mu[i]*phi[i];moment+=h*shear;
    }
    for(let i=0;i<N;i++){
      phi[i]=y+.5*h*angle+.125*h*bend[i];
      y+=h*(angle+.5*bend[i]);angle+=bend[i];
    }
    lambda=1/y;
    phi=phi.map(v=>v*lambda);
  }
  const shape=u=>u>=1?1:phi[Math.max(0,Math.floor(u*N))];
  const m1=sum(mu.map((m,i)=>m*phi[i])),m2=sum(mu.map((m,i)=>m*phi[i]**2));
  return {k:m2*lambda,mass:ref.mass,m1,m2,s1:m1/ref.mass,s2:m2/ref.mass,shape,
    tipShare:sum(mu.slice(48))/ref.mass};
}
function pineTorsion(s,twigs){
  const axis=s.end.map((v,i)=>(v-s.start[i])/s.length);
  let stiffness=0,inertia=0,y=0,z=0,w=0;
  for(let i=0;i<48;i++){
    const r=s.measured?firRadius(s.radius,(i+.5)/48):s.radius*(1-.7*(i+.5)/48);
    // Linear twist mode phi=x/L gives k = integral GJ (phi prime)^2 dx.
    stiffness+=1.6e8*Math.PI*r**4/(2*48*s.length);
  }
  for(const q of twigs){
    const d=q.end.map((v,i)=>v-q.start[i]);
    const u=.65*(axis[0]*d[2]-axis[2]*d[0]),v=.65*d[1];
    const a=(q.areaWeight??Math.hypot(...d))*q.f;
    inertia+=.16*a*q.f*(u*u+v*v);
    y+=a*v;z+=a*u;w+=a;
  }
  return {axis,k:stiffness,I:Math.max(.0001,inertia),y:y/(w||1),z:z/(w||1)};
}
function twistPoint(p,main,weight){
  if(!main.twist)return p;
  const [x,y,z]=main.axis,a=weight*main.twist,s=Math.sin(a),c=Math.cos(a);
  const u=p[0]-main.start[0],v=p[1]-main.start[1],w=p[2]-main.start[2];
  const d=(x*u+y*v+z*w)*(1-c);
  return [p[0]+(c-1)*u+s*(y*w-z*v)+x*d,p[1]+(c-1)*v+s*(z*u-x*w)+y*d,p[2]+(c-1)*w+s*(x*v-y*u)+z*d];
}
function treeModes(roots,shoots,aero=false){
  const size=4*Math.max(...shoots.map(s=>s.id+1));
  const foliage=new Float32Array(size*3);
  const stats={maxTwist:0,maxClosure:0};
  const trees=roots.map(([x,z,H,r],id)=>({id,b:pineBeam(H,r,.13*r,4e9),children:[]}));
  for(const s of shoots)if(s.beam){
    const h=s.y*.1;
    const torsion=aero?pineTorsion(s,shoots.filter(q=>q.id===s.id&&q!==s)):null;
    if(aero){
      s.axis=torsion.axis;
      foliage.set(s.start,size+4*s.id);
      foliage.set(s.axis,2*size+4*s.id);
    }
    trees[s.tree].children.push({main:s,torsion,id:s.id,b:s.beam,L:s.length,a:h*h*(2.4-1.4*h)});
  }
  function step(state,wind,loads,dt=1/30){
    const h=dt/4;
    for(const tree of trees){
      const t=tree.id*4,root=tree.b;
      let mass=root.m2;
      for(const c of tree.children){
        const b=c.b,s=loads?.get(c.id)||0;
        c.m=b.m2+s*b.s2;c.cross=c.a*(b.m1+s*b.s1);
        mass+=c.a*c.a*(b.mass+s);
        if(aero){
          const j=4*c.id,p=c.torsion;
          const x=wind[j]-state[j+2]-c.a*state[t+2],z=wind[j+1]-state[j+3]-c.a*state[t+3],y=wind[j+3];
          const speed=Math.hypot(x,y,z),ratio=speed*speed/(100+speed*speed);
          const close=foliage[j+1],follow=-Math.expm1(-dt/(ratio>close?.095:.38));
          foliage[j+1]+=follow*(ratio-close);
          const gain=-Math.expm1(-dt/.12)/Math.max(.001,speed);
          for(const [i,u] of [[2,x],[3,z]])foliage[j+i]+=gain*(u-speed*foliage[j+i]);
          foliage[j+2*size+3]+=gain*(y-speed*foliage[j+2*size+3]);
          c.area=1-.45*foliage[j+1];
          const cross=p.axis[0]*z-p.axis[2]*x;
          const pressure=.61*.27*c.L*c.area*speed;
          const I=p.I+s*.012,damp=.54*Math.sqrt(p.k*I)+.002*speed;
          let q=foliage[j],v=foliage[j+size+3];
          for(let it=0;it<4;it++){
            const cos=Math.cos(q),sin=Math.sin(q);
            const moment=pressure*((p.y*cos-p.z*sin)*cross-(p.z*cos+p.y*sin)*y);
            const k=p.k*(1+6*q*q);
            v=(I*v+h*(moment-k*q))/(I+h*damp+h*h*k);
            q+=h*v;
          }
          foliage[j]=q;foliage[j+size+3]=v;c.main.twist=foliage[j];
          stats.maxTwist=Math.max(stats.maxTwist,Math.abs(q));
          stats.maxClosure=Math.max(stats.maxClosure,foliage[j+1]);
        }
        c.d=c.m+h*.47*Math.sqrt(b.k*c.m)+h*h*b.k;
      }
      const d=mass+h*.42*Math.sqrt(root.k*mass)+h*h*root.k;
      for(let n=0;n<4;n++)for(let axis=0;axis<2;axis++){
        const i=t+axis;
        let D=d,R=mass*state[i+2]+h*(wind[i]*wind[t+2]*1.6-root.k*state[i]);
        for(const c of tree.children){
          const j=4*c.id+axis,k=c.b.k;
          const u=wind[j]-state[j+2]-c.a*state[i+2];
          const ix=4*c.id;
          const speed=aero?Math.hypot(wind[ix]-state[ix+2]-c.a*state[t+2],
            wind[ix+1]-state[ix+3]-c.a*state[t+3],wind[ix+3]):wind[ix+2];
          const f=.61*.27*c.L*u*Math.min(24,speed)*(c.area??1);
          const bend=state[j]/c.L;
          const denom=c.d+h*h*k*6*bend*bend;
          c.di=1/denom;
          c.r=c.m*state[j+2]+c.cross*state[i+2]+h*(c.b.s1*f-k*state[j]*(1+6*bend*bend));
          R+=c.cross*state[j+2]+h*c.a*f-c.cross*c.r*c.di;
          D-=c.cross*c.cross*c.di;
        }
        const v=R/D;
        state[i+2]=v;state[i]+=h*v;
        for(const c of tree.children){
          const j=c.id*4+axis;
          state[j+2]=(c.r-c.cross*v)*c.di;
          state[j]+=h*state[j+2];
        }
      }
    }
  }
  return {trees,step,foliage,stats};
}
