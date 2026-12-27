'use strict';

// SI, y down. The caller supplies local air velocity, not a specific scene.
// Effective projected area and rocking are tunable visual approximations.
function stepSnowflake(p,dt,time,fall,phase,airX,airY,airZ){
  if(p.pitch===undefined){
    p.pitch=.48*Math.sin(phase);
    p.spin=0;
    p.flatness=.5+.45*Math.sin(phase*5.7);
  }
  const flat=p.flatness;
  const frequency=3.1+2.7*flat;
  const slip=airX-p.vx;
  const target=(.28+.57*flat)*Math.sin(time*frequency+phase)
    +.19*Math.sin(time*2.07+phase*3.3)+.36*Math.tanh(slip);
  // Damped angular response. Studio ticks are at most 1/8 second.
  const omega=6+1.8*flat;
  p.spin=(p.spin+omega*omega*(target-p.pitch)*dt)/(1+1.28*omega*dt);
  p.pitch+=dt*p.spin;
  const sin=Math.sin(p.pitch);
  const area=1-.64*flat*sin*sin;
  const terminal=fall/Math.sqrt(area);
  const tau=terminal/9.81;
  const response=-Math.expm1(-dt/tau);
  const x=airX+terminal*(.13+.43*flat)*sin;
  const y=airY+terminal;
  const z=airZ+.16*flat*terminal*Math.sin(time*frequency*.71+phase);
  const ax=(x-p.vx)*response,ay=(y-p.vy)*response,az=(z-p.vz)*response;
  p.x+=x*dt-tau*ax;p.y+=y*dt-tau*ay;p.z+=z*dt-tau*az;
  p.vx+=ax;p.vy+=ay;p.vz+=az;
}
