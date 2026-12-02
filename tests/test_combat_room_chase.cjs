'use strict';
const { test }=require('node:test');
const assert=require('node:assert/strict');
const crypto=require('node:crypto');
require('../solbreaker/assets/combat-room-chase.js');

function context() {
  const ops=[];
  const ctx={ops};
  for(const name of ['save','restore','fill','stroke','beginPath','closePath','moveTo','lineTo','fillRect','strokeRect'])
    ctx[name]=(...args)=>{
      for(const x of args) assert.ok(Number.isFinite(x),'nonfinite projected coordinate');
      ops.push([name,...args,typeof ctx.fillStyle==='string' ? ctx.fillStyle : '',ctx.strokeStyle]);
    };
  ctx.createLinearGradient=()=>({addColorStop(){}});
  return ctx;
}
function fixture() {
  const z=Buffer.alloc(18);
  return {w:640,h:360,seat:{actor_id:10},side:1,aim:null,
    actors:new Map([[10,{id:10,team:1,max_hp:100}],[20,{id:20,team:2,max_hp:100}]]),
    frame:{actors:[[10,0,0,0,0,0,0,100]]},
    terrain:{bounds:[-80,-80,80,80],heights:{size:3,offset:0,scale:1,encoding:'u16le-base64',data:z.toString('base64')}}};
}
function digest(args) {
  const ctx=context();
  assert.equal(drawChase(ctx,args),true);
  assert.ok(ctx.ops.some(o=>o[0]==='fill'),'Expected projected terrain and vehicle faces');
  return crypto.createHash('sha256').update(JSON.stringify(ctx.ops)).digest('hex');
}
test('only personally supplied frame actors change the scene',()=>{
  const f=fixture(), initial=digest(f);
  f.actors.set(157,{id:157,team:2,max_hp:120});
  assert.equal(digest(f),initial);
  f.frame.actors.push([20,0,0,23,1,0,.1,70]);
  assert.notEqual(digest(f),initial);
});
test('local recorded turret rotation, hull heading, and ground relief affect the scene',()=>{
  const f=fixture(), initial=digest(f);
  f.frame.actors[0][5]=1.1;
  assert.notEqual(digest(f),initial);
  f.frame.actors[0][4]=Math.PI/2;
  const turned=digest(f);assert.notEqual(turned,initial);
  const elevated=Buffer.alloc(18); elevated.writeUInt16LE(12,4);
  f.terrain={...f.terrain,heights:{...f.terrain.heights,data:elevated.toString('base64')}};
  assert.notEqual(digest(f),turned);
});
test('only a contemporaneous recorded shot marks the observer',()=>{
  const f=fixture(), ordinary=digest(f);
  assert.notEqual(digest({...f,shotAge:.06}),ordinary);
  assert.equal(digest({...f,shotAge:2}),ordinary);
  assert.equal(digest({...f,shotAge:null}),ordinary);
});
test('unavailable observer or unrecognized elevation returns control to the map viewer',()=>{
  const f=fixture(),ctx=context();
  assert.equal(drawChase(ctx,{...f,seat:{actor_id:99}}),false);
  assert.equal(drawChase(ctx,{...f,terrain:{}}),false);
  assert.equal(ctx.ops.length,0);
});
test('recorded gun view follows the native ray independently of the schematic hull',()=>{
  const f=fixture();
  f.gunView=true;
  assert.equal(drawChase(context(),f),false);
  f.frame.gun=[0,2.5,0,0,0,1];
  f.frame.actors.push([20,0,0,23,1,0,.1,70]);
  const initial=digest(f);
  f.frame.actors[0][4]=Math.PI;
  f.frame.actors[0][5]=.7;
  assert.equal(digest(f),initial);
  f.frame.gun=[0,2.5,0,1,0,0];
  assert.notEqual(digest(f),initial);
});
