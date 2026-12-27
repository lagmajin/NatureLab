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
function treeModes(roots,shoots){
  const trees=roots.map(([x,z,H,r],id)=>({id,b:pineBeam(H,r,.13*r,4e9),children:[]}));
  for(const s of shoots)if(s.beam){
    const h=s.y*.1;
    trees[s.tree].children.push({id:s.id,b:s.beam,L:s.length,a:h*h*(2.4-1.4*h)});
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
        c.d=c.m+h*.47*Math.sqrt(b.k*c.m)+h*h*b.k;
      }
      const d=mass+h*.42*Math.sqrt(root.k*mass)+h*h*root.k;
      for(let n=0;n<4;n++)for(let axis=0;axis<2;axis++){
        const i=t+axis;
        let D=d,R=mass*state[i+2]+h*(wind[i]*wind[t+2]*1.6-root.k*state[i]);
        for(const c of tree.children){
          const j=4*c.id+axis,k=c.b.k;
          const u=wind[j]-state[j+2]-c.a*state[i+2];
          const f=.61*.27*c.L*u*Math.min(24,wind[4*c.id+2]);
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
  return {trees,step};
}
