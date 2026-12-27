"""Verify same-tick NPR switching, snow conservation and replay on WebGL2."""
from pathlib import Path
from playwright.sync_api import sync_playwright

def check():
    with sync_playwright() as pw:
        b=pw.chromium.launch(args=['--use-angle=d3d11','--ignore-gpu-blocklist','--allow-file-access-from-files'],ignore_default_args=['--disable-gpu'])
        p=b.new_page()
        errors=[]
        p.on('pageerror',lambda e:errors.append(str(e)))
        p.add_init_script('window.rainSceneMeshes=[];')
        url=Path(__file__).with_name('rain3d-proto.html').resolve().as_uri()
        p.goto(url+'?mode=snow&bg=misty_pines&showmesh=1&occupancy=texture&windMode=neural',timeout=180000)
        result=p.evaluate("""()=>{
          const sample=(t,style)=>{
            styleControl.value=style;
            renderAt(t);
            const rgba=new Uint8Array(4*W*H);
            gl.readPixels(0,0,W,H,gl.RGBA,gl.UNSIGNED_BYTE,rgba);
            let hash=0;
            for(let i=0;i<rgba.length;i+=13)hash=(Math.imul(hash,31)+rgba[i])>>>0;
            return {hash,b:snowBudget(),error:gl.getError()};
          };
          const a=['natural','anime','illustration','natural'].map(style=>sample(3.2,style));
          renderAt(4);
          a.push(sample(3.2,'natural'));
          const frames=[sample(3.2,'anime'),sample(3.2+1/30,'anime')];
          const velocity=new Float32Array(W*H*4);
          gl.bindFramebuffer(gl.FRAMEBUFFER,depthRT.fbo);
          gl.readPixels(0,0,W,H,gl.RGBA,gl.FLOAT,velocity);
          gl.bindFramebuffer(gl.FRAMEBUFFER,null);
          let moving=0;
          for(let i=0;i<velocity.length;i+=4){
            const m=Math.floor(velocity[i+1]);
            if((m===1||m===2||m===4)&&Math.hypot(W*velocity[i+2],H*velocity[i+3])>.05)moving++;
          }
          if(!moving)throw Error('missing branch motion');
          gl.bindFramebuffer(gl.FRAMEBUFFER,flakeVelocity.fbo);
          gl.readPixels(0,0,W,H,gl.RGBA,gl.FLOAT,velocity);
          gl.bindFramebuffer(gl.FRAMEBUFFER,null);
          let flakes=0;
          for(let i=0;i<velocity.length;i+=4)
            if(velocity[i+2]>0&&Math.hypot(W*velocity[i],H*velocity[i+1])>.1)flakes++;
          if(!flakes)throw Error('missing snow motion');
          stylePass.reset();
          const fresh=sample(3.2+1/30,'anime');
          if(frames[1].hash===fresh.hash||frames[1].error||fresh.error)throw Error('temporal pass');
          return a;
        }""")
        assert not errors,errors
        assert all(not a['error'] for a in result)
        assert len({a['hash'] for a in result[:3]})==3
        assert result[0]==result[3]==result[4], [a['hash'] for a in result]
        assert all(a['b']==result[0]['b'] and abs(a['b']['residualKg'])<1e-6 for a in result)
        mass=result[0]['b']
        assert mass['captured']>0 and mass['shed']>0 and mass['maxSag']>0
        assert abs(mass['initialBranchKg']+mass['captured']-mass['shed']-mass['melted']-mass['branchKg'])<1e-7
        print('Style and rewind checks passed',[a['hash'] for a in result])
        b.close()

if __name__=='__main__':
    check()
