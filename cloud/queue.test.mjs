import test from "node:test";
import assert from "node:assert/strict";
import {direct,quote} from "./queue.mjs";
const base={duration:5,price:"0.1000",budget:"1.50",retakes:1};
const story=[{prompt:"雨"},{prompt:"晴",anchor:0}];
test("budget covers every first take and only approved retakes",()=>{
  assert.deepEqual(quote(base,2),{cost:5000,limit:3,maximum:15000,base:10000});
  assert.equal(quote({...base,budget:"1.4999"},2).limit,2);
  assert.equal(quote({...base,budget:"90",retakes:0},2).limit,2);
  for(const budget of ["0","0.9999","0.99999","",Infinity,-1,"1e4"])
    assert.throws(()=>quote({...base,budget},2));
});
test("only retries after completed check, propagates the accepted final frame",async()=>{
  const entries=[];
  const result=await direct(base,story,{check(){},async shoot(p,img,e){
    entries.push([p.prompt,img,e.estimate]);
    return e.sent===1?{reason:"black"}:{last:"frame"+e.sent};
  }});
  assert.deepEqual(entries,[["雨",undefined,5000],["雨",undefined,10000],["晴","frame2",15000]]);
  assert.equal(result.length,2);
});
test("insufficient spare budget and ambiguous submission both stop immediately",async()=>{
  for(const uncertain of [true,false]){
    let count=0;
    const shoot=async()=>{count++;if(uncertain)throw Error("unknown");return {reason:"still"};};
    await assert.rejects(direct({...base,budget:uncertain?"2":"1"},story,{check(){},shoot}),uncertain?/unknown/:/额度/);
    assert.equal(count,1);
  }
});
test("stopping blocks later submissions",async()=>{
  let count=0;
  const shoot=async()=>{count++;return {last:"image"};};
  await assert.rejects(direct(base,story,{shoot,check(){if(count)throw Error("stop");}}),/stop/);
  assert.equal(count,1);
});

test("resume reuses approved shots and budgets only the remainder",async()=>{
  const calls=[];
  const result=await direct({...base,budget:"0.5"},story,{prefix:[{last:"first"}],check(){},
    async shoot(plan,image,entry){calls.push([image,entry.index,entry.estimate]);return {last:"second"};}});
  assert.deepEqual(calls,[["first",1,5000]]);
  assert.equal(result.length,2);
});
