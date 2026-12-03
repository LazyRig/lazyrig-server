const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const {test} = require('node:test');
const c = vm.createContext({window:{}});
vm.runInContext(fs.readFileSync(path.join(__dirname,'../lazyrig/web/client.js'),'utf8'),c);
const api=c.window.InferenceClient;
const model = (step,max=1024) => ({id:'test',image_size_constraints:{multiple_of:step, minimum:256, configured_max_width:max,configured_max_height:max}});
test('automatic rejects neither invented size nor ratio; it preserves auto across model grids',()=>{
  for(const step of [16,32,64]) {
    const result=api.resolveImageSize(model(step),'auto','Edit Picture 1 with Picture 2.',{size:'1024x683',aspect_ratio:'16:9'});
    assert.equal(result.size,'auto');
    assert.equal(result.adjustment,null);
  }
});
test('explicit pixels map deterministically to each model grid, with a receipt',()=>{
  assert.equal(api.resolveImageSize(model(16),'auto','Make it 1024 × 683',{size:'400x400'}).size,'1024x688');
  assert.equal(api.resolveImageSize(model(32,2752),'auto','Make it 1377x928').adjustment.requested,'1377x928');
  assert.equal(api.resolveImageSize(model(32,2752),'auto','Make it 1377x928').size,'1376x928');
  assert.equal(api.resolveImageSize(model(64),'1024x683','Make it 512x320').size,'1024x704');
  assert.equal(api.resolveImageSize(model(16),'auto','Make it 1024x672').adjustment,null);
  assert.throws(()=>api.exactSize(model(16),'1024x683'));
  assert.equal(api.nearestSize(model(16),'1111x123'),'1024x256');
});
