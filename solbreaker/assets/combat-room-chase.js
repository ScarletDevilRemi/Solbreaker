/* Offline reconstruction in native +Y-up coordinates. The caller supplies only
 * the followed seat's recorded perspective. Roster metadata never creates actors. */
(() => {
  'use strict';
  const meshes = new WeakMap();
  const clamp = (x, lo, hi) => Math.max(lo, Math.min(hi, x));
  const rgb = c => 'rgb(' + c.map(v => Math.round(clamp(v, 0, 255))).join(',') + ')';

  function loadTerrain(layer) {
    if (!layer || typeof layer !== 'object') return null;
    if (meshes.has(layer)) return meshes.get(layer);
    const source = layer.heights, bounds = layer.bounds;
    if (!source || source.encoding !== 'u16le-base64' || !Array.isArray(bounds) ||
        bounds.length !== 4 || !bounds.every(Number.isFinite)) return null;
    const n = source.size, [xmin,zmin,xmax,zmax] = bounds;
    if (!Number.isInteger(n) || n < 2 || n > 257 || !(xmax > xmin && zmax > zmin) ||
        !Number.isFinite(source.scale) || source.scale < 0 || !Number.isFinite(source.offset) ||
        typeof source.data !== 'string' || source.data.length !== 4*Math.ceil(n*n*2/3)) return null;
    let bytes;
    try { bytes = atob(source.data); } catch { return null; }
    if (bytes.length !== 2*n*n) return null;
    const heights = new Float32Array(n*n);
    let low = Infinity, high = -Infinity;
    for (let i=0; i<heights.length; i++) {
      heights[i] = source.offset + (bytes.charCodeAt(2*i) + 256*bytes.charCodeAt(2*i+1))*source.scale;
      low = Math.min(low, heights[i]); high = Math.max(high, heights[i]);
    }
    function height(x,z) {
      const u = clamp((x-xmin)/(xmax-xmin)*(n-1), 0, n-1);
      const v = clamp((zmax-z)/(zmax-zmin)*(n-1), 0, n-1);
      const i = Math.min(n-2, Math.floor(u)), j = Math.min(n-2, Math.floor(v));
      const a=j*n+i, fx=u-i, fz=v-j;
      return (1-fz)*((1-fx)*heights[a]+fx*heights[a+1]) +
             fz*((1-fx)*heights[a+n]+fx*heights[a+n+1]);
    }
    const cells = Math.min(64,n-1), vertices = [], tiles = [];
    const dx=(xmax-xmin)/cells, dz=(zmax-zmin)/cells;
    for (let j=0; j<=cells; j++) {
      for (let i=0; i<=cells; i++) {
        const x=xmin+i*dx, z=zmax-j*dz;
        vertices.push([x,height(x,z),z]);
      }
    }
    for (let j=0; j<cells; j++) {
      for (let i=0; i<cells; i++) {
        const a=j*(cells+1)+i, b=a+1, c=b+cells+1, d=c-1;
        const y=(vertices[a][1]+vertices[b][1]+vertices[c][1]+vertices[d][1])*.25;
        const east=(vertices[b][1]+vertices[c][1]-vertices[a][1]-vertices[d][1])/(2*dx);
        const south=(vertices[c][1]+vertices[d][1]-vertices[a][1]-vertices[b][1])/(2*dz);
        const shade=clamp((.85+.48*east+.42*south)/Math.hypot(1,east,south),.23,1.25);
        const tint=clamp((y-low)/Math.max(1,high-low),0,1);
        const color=[53+65*tint,78+42*tint,71+21*tint].map(v=>v*(.48+.56*shade));
        // Four distance bands add depth to the measured hills without adding scenery.
        const fog=[0,.13,.27,.43].map(f=>rgb(color.map((v,k)=>v*(1-f)+[140,164,164][k]*f)));
        tiles.push({indices:[a,b,c,d], fog, north:j%4===0, west:i%4===0});
      }
    }
    const mesh={height,vertices,tiles};
    meshes.set(layer,mesh);
    return mesh;
  }

  function camera(own, ground, w, h, gun) {
    const yaw=gun ? Math.atan2(gun[3],gun[5]) : own[4], sy=Math.sin(yaw), cy=Math.cos(yaw);
    const x=gun ? gun[0] : own[1]-13.5*sy, z=gun ? gun[2] : own[3]-13.5*cy;
    const y=gun ? gun[1] : Math.max(own[2]+6.1, ground.height(x,z)+3.4);
    const pitch=gun ? Math.atan2(gun[4],Math.hypot(gun[3],gun[5])) : Math.atan2(own[2]+1.25-y,21);
    const sp=Math.sin(pitch), cp=Math.cos(pitch), focal=Math.min(h*1.04,w*.98);
    function view(p) {
      const dx=p[0]-x, dy=p[1]-y, dz=p[2]-z, flat=dx*sy+dz*cy;
      return [dx*cy-dz*sy,dy*cp-flat*sp,flat*cp+dy*sp];
    }
    function screen(p) {
      return [w*.5+focal*p[0]/p[2], h*(gun ? .5 : .46)-focal*p[1]/p[2]];
    }
    return {view,screen,x,y,z,focal};
  }

  function nearClip(points) {
    const near=.65, out=[];
    let last=points[points.length-1];
    for (const p of points) {
      if ((last[2]>=near)!==(p[2]>=near)) {
        const t=(near-last[2])/(p[2]-last[2]);
        out.push([last[0]+(p[0]-last[0])*t,last[1]+(p[1]-last[1])*t,near]);
      }
      if (p[2]>=near) out.push(p);
      last=p;
    }
    return out;
  }

  function polygon(ctx, points, color, outline) {
    ctx.beginPath();
    ctx.moveTo(points[0][0],points[0][1]);
    for (let i=1;i<points.length;i++) ctx.lineTo(points[i][0],points[i][1]);
    ctx.closePath(); ctx.fillStyle=color; ctx.fill();
    if (outline) {ctx.strokeStyle=outline; ctx.lineWidth=.75; ctx.stroke();}
  }

  function drawGround(ctx, ground, cam, w, h) {
    const view=ground.vertices.map(cam.view), near=.65;
    const screen=view.map(p=>p[2]>=near ? cam.screen(p) : null);
    const queue=[];
    for (const tile of ground.tiles) {
      const ids=tile.indices, z=ids.map(i=>view[i][2]);
      if (Math.max(...z)<near) continue;
      const points=Math.min(...z)>=near ? ids.map(i=>screen[i])
                                         : nearClip(ids.map(i=>view[i])).map(cam.screen);
      if (points.length<3 || points.every(p=>p[0]<0) || points.every(p=>p[0]>w) ||
          points.every(p=>p[1]<0) || points.every(p=>p[1]>h)) continue;
      const depth=(z[0]+z[1]+z[2]+z[3])*.25;
      const color=tile.fog[depth<65 ? 0 : depth<135 ? 1 : depth<220 ? 2 : 3];
      const grid=[];
      for(const [use,p,q] of [[tile.north,0,1],[tile.west,0,3]]) {
        if(use && Math.max(z[p],z[q])>=near) {
          // The reference grid follows actual sampled terrain, including relief.
          let a=view[ids[p]], b=view[ids[q]];
          if(a[2]<near || b[2]<near) {
            const t=(near-a[2])/(b[2]-a[2]);
            const cross=[a[0]+(b[0]-a[0])*t,a[1]+(b[1]-a[1])*t,near];
            if(a[2]<near) a=cross; else b=cross;
          }
          grid.push([cam.screen(a),cam.screen(b)]);
        }
      }
      queue.push({points,color,depth,grid});
    }
    queue.sort((a,b)=>b.depth-a.depth);
    for(const f of queue) {
      polygon(ctx,f.points,f.color,f.color);
      if(f.grid.length && f.depth<165) {
        ctx.lineWidth=.7; ctx.strokeStyle='rgba(194,211,178,.15)'; ctx.beginPath();
        for(const [a,b] of f.grid) {ctx.moveTo(...a);ctx.lineTo(...b);}
        ctx.stroke();
      }
    }
  }

  // Six-sided and eight-sided prisms depict a schematic hull and turret. Their
  // dimensions are drawing constants; only the position and angles are recorded.
  function drawVehicle(ctx, row, cam, palette, flash) {
    const [,x,y,z,hull,turret,pitch]=row, faces=[];
    function world(right,up,forward,yaw) {
      return [x+right*Math.cos(yaw)+forward*Math.sin(yaw), y+up,
              z-right*Math.sin(yaw)+forward*Math.cos(yaw)];
    }
    function face(points,color) {
      const v=points.map(cam.view), clipped=nearClip(v);
      if (clipped.length<3) return;
      faces.push({points:clipped.map(cam.screen),color,depth:v.reduce((s,p)=>s+p[2],0)/v.length});
    }
    function prism(rim, lower, upper, scale, yaw, colors) {
      const bottom=rim.map(([r,f])=>world(r,lower,f,yaw));
      const top=rim.map(([r,f])=>world(r*scale,upper,f*scale,yaw));
      for(let i=0;i<rim.length;i++) {
        const j=(i+1)%rim.length;
        face([bottom[i],bottom[j],top[j],top[i]],colors[i%2]);
      }
      face(top,colors[2]);
    }
    for (const side of [-1,1]) {
      const a=side*1.13,b=side*1.56;
      prism([[a,2.9],[b,2.9],[b,-2.75],[a,-2.75]],.1,1.02,1,hull,['#202d2e','#344242','#43504c']);
    }
    const hullRim=[[-1.10,3.14],[1.10,3.14],[1.48,2.2],[1.48,-2.63],[1.1,-3.0],[-1.1,-3.0],[-1.48,-2.63],[-1.48,2.2]];
    const turretRim=[[-.63,1.33],[.63,1.33],[.98,.68],[1,-.87],[.69,-1.38],[-.69,-1.38],[-1,-.87],[-.98,.68]];
    prism(hullRim,.7,1.45,.93,hull,palette);
    // Deck and hatch details are common schematic drawing shapes.
    for(let f=-2.48;f< -1.53;f+=.20)
      face([world(-.84,1.47,f,hull),world(.84,1.47,f,hull),world(.84,1.47,f+.09,hull),world(-.84,1.47,f+.09,hull)],palette[1]);
    prism(turretRim,1.44,2.25,.82,hull+turret,palette);
    const hatch=Array.from({length:8},(_,i)=>{
      const t=i*Math.PI/4;
      return world(.34+.31*Math.cos(t),2.27,-.29+.31*Math.sin(t),hull+turret);
    });
    face(hatch,palette[0]);
    const end=1.15+3.9*Math.cos(pitch), farY=1.91-3.9*Math.sin(pitch);
    const yaw=hull+turret, barrel=[];
    for (const [up,f,r] of [[1.91,1.15,.13],[farY,end,.10]]) {
      barrel.push([world(-r,up-r,f,yaw),world(r,up-r,f,yaw),world(r,up+r,f,yaw),world(-r,up+r,f,yaw)]);
    }
    for(let i=0;i<4;i++) face([barrel[0][i],barrel[0][(i+1)%4],barrel[1][(i+1)%4],barrel[1][i]],i%2 ? palette[1] : palette[0]);
    face(barrel[1],palette[1]);
    faces.sort((a,b)=>b.depth-a.depth);
    for(const f of faces) polygon(ctx,f.points,f.color,'#243332');
    if(flash) {
      const p=cam.view(world(0,farY,end,yaw));
      if(p[2]>.65) {
        const [u,v]=cam.screen(p), r=clamp(cam.focal*.25/p[2],2,10);
        polygon(ctx,[[u-r,v],[u,v-r],[u+r,v],[u,v+r]],'#fff0a4',null);
      }
    }
  }

  function terrainHides(cam,ground,x,y,z) {
    const dx=x-cam.x, dz=z-cam.z, steps=Math.ceil(Math.hypot(dx,dz)/4.);
    for(let i=1;i<steps;i++) {
      const k=i/steps;
      if (ground.height(cam.x+k*dx,cam.z+k*dz)>cam.y+k*(y-cam.y)+.25) return true;
    }
    return false;
  }

  function drawChase(ctx,{w,h,frame,seat,actors,side,aim,terrain,capture,colors,shotAge,gunView=false}) {
    const ground=loadTerrain(terrain);
    if (!ground || !Array.isArray(frame?.actors) || !(w>0 && h>0)) return false;
    const own=frame.actors.find(r=>r[0]===seat?.actor_id);
    if (!own) return false;
    const gun=gunView ? frame.gun : null;
    if (gunView && (!Array.isArray(gun) || gun.length!==6 || !gun.every(Number.isFinite))) return false;
    const cam=camera(own,ground,w,h,gun);
    const sky=ctx.createLinearGradient(0,0,0,h);
    sky.addColorStop(0,'#557986'); sky.addColorStop(.46,'#b8c6bd'); sky.addColorStop(1,'#838e7f');
    ctx.save();
    ctx.fillStyle=sky; ctx.fillRect(0,0,w,h);
    drawGround(ctx,ground,cam,w,h);
    if (capture?.position && capture.radius>0) {
      const [x,,z]=capture.position;
      ctx.strokeStyle='rgba(248,231,167,.72)'; ctx.lineWidth=1.5; ctx.beginPath();
      let prior=false;
      for(let i=0;i<=64;i++) {
        const angle=i*Math.PI/32, px=x+Math.cos(angle)*capture.radius, pz=z+Math.sin(angle)*capture.radius;
        const py=ground.height(px,pz)+.06, point=cam.view([px,py,pz]);
        if (point[2]<.65 || terrainHides(cam,ground,px,py+.3,pz)) {prior=false;continue;}
        const [u,v]=cam.screen(point); if(prior) ctx.lineTo(u,v); else ctx.moveTo(u,v); prior=true;
      }
      ctx.stroke();
    }
    const entries=actors instanceof Map ? actors : new Map((actors||[]).map(a=>[a.id,a]));
    const visible=[];
    for (const row of frame.actors) {
      if (gunView && row[0]===own[0]) continue;
      const meta=entries.get(row[0]);
      if (!meta) continue;
      const point=cam.view([row[1],row[2]+2.6,row[3]]);
      if(point[2]<=.7 || terrainHides(cam,ground,row[1],row[2]+2.6,row[3])) continue;
      const [u,v]=cam.screen(point);
      if(u< -w*.1 || u>w*1.1 || v< -h*.15 || v>h*1.2) continue;
      visible.push({row,meta,depth:point[2],u,v});
    }
    visible.sort((a,b)=>b.depth-a.depth);
    for(const {row,meta,depth,u,v} of visible) {
      const self=row[0]===own[0], friend=meta.team===side, alive=row[7]>0;
      const palette= !alive ? ['#454f4b','#323c39','#61706a'] : self
        ? ['#907a46','#78663d','#c4ac69'] : friend ? ['#5e877c','#456b65','#87ae97']
        : ['#956562','#775454','#b6877a'];
      drawVehicle(ctx,row,cam,palette,self && alive && Number.isFinite(shotAge) && shotAge>=0 && shotAge<.12);
      if (!self && alive && depth<210) {
        const tint=friend ? (colors?.ally||'#86d8c0') : (colors?.rival||'#ffa29b');
        const width=clamp(290/(depth+3),12,32), labelY=v-7;
        ctx.fillStyle='#202b2a';ctx.fillRect(u-width/2-1,labelY-1,width+2,5);
        ctx.fillStyle=tint;ctx.fillRect(u-width/2,labelY,width*clamp(row[7]/Math.max(1,meta.max_hp),0,1),3);
        if(row[0]===aim) {
          ctx.strokeStyle=tint;ctx.lineWidth=1.5;ctx.strokeRect(u-width/2-3,labelY-3,width+6,9);
        }
      }
    }
    ctx.restore();
    return true;
  }

  globalThis.drawChase=drawChase;
})();
