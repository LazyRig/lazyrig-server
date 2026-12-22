// Run with node tests/dashboard_delta_contract.cjs
const assert = require('node:assert/strict');
const path = require('node:path');
const vm = require('node:vm');
const fs = require('node:fs');
global.window = {};
global.location = {origin: 'http://127.0.0.1:8765'};
global.crypto ??= require('node:crypto').webcrypto;
vm.runInThisContext(fs.readFileSync(path.join(__dirname, '../lazyrig/web/client.js'), 'utf8'));
const client = window.InferenceClient;
const json = value => new Response(JSON.stringify(value));
const frame = (seq, content, reason, extra={}) => ({
  seq, kind:'text', content, append_to:null, reasoning_content:reason, ...extra
});

function asStream(frames) {
  const encoded = new TextEncoder().encode(': heartbeat\n\n' +
    frames.map(f=>'id: '+f.seq+'\ndata: '+JSON.stringify(f)+'\n\n').join('') +
    'event: end\ndata: {}\n\n');
  return new Response(new ReadableStream({
    start(c) {
      // Split delimiters and UTF-8 multi-byte code points.
      for (const byte of encoded) c.enqueue(Uint8Array.of(byte));
      c.close();
    }
  }));
}

async function scenario(broken) {
  const body = {model:'local', messages:[{role:'user',content:'Fixture'}],
    tools:[{type:'function',function:{name:'fixture',parameters:{type:'object'}}}]};
  const m = {content:'',artifacts:[],status:'submitting'};
  const thread = {messages:[m]};
  m.workflow = client.create({task:'chat',body,settings:{},models:[{id:'local',pipeline:'llm'}],
    user:body.messages[0],sources:[],toolLimits:client.toolLimitDefaults});
  const posts=[], seen=[], saves=[], cursors=[];
  let complete=false;
  const answer='Corrected 🎮';
  await client.run(thread,m,{
    save:async()=>saves.push([m.status,m.workflow.step?.seq]),
    render:()=>{ if (m.workflow.step?.seq) seen.push([m.workflow.step.seq,m.content,m.reasoning]); },
    controller:()=>{},
    fetch:async(url,opts={})=>{
      if (url==='/v1/chat/completions') {
        posts.push(opts.headers['Idempotency-Key']);
        return json({id:posts[0]});
      }
      if (url.endsWith('/result')) return json({choices:[{finish_reason:'stop',message:{role:'assistant',content:answer}}]});
      if (!url.includes('/events?')) return json({status:complete?'completed':'running',
        content:complete?answer:'newer job snapshot',reasoning_content:'reason'});
      const params=new URL(url,location.origin).searchParams;
      if (!url.startsWith('/api/dashboard/jobs/') || cursors.length>=2)
        return jsonError();
      cursors.push(Number(params.get('after')));
      if (broken && cursors.length===1)
        return asStream([frame(2,'old','x'),frame(3,'lost','',{append_to:1})]);
      complete=true;
      const frames=[frame(5,'','ré'),frame(6,'','ason'),frame(8,'雪 🎮 ',''),
        frame(10,'e\u0301<tool_call>',''),frame(11,'SECRET',''),frame(12,'more','')];
      for(let i=1;i<frames.length;i++) frames[i].append_to=frames[i-1].seq;
      frames.push(frame(15,'event: end','fixed reason'),frame(16,answer,'reason',{final:true}));
      return asStream(frames);
    }
  });
  function jsonError(){return new Response('{"error":"unexpected request"}',{status:400});}
  assert.equal(posts.length,1);
  assert.deepEqual(cursors,broken?[0,2]:[0]);
  assert.equal(m.status,'completed');
  assert.equal(m.content,answer);
  assert(!JSON.stringify(seen).includes('SECRET'));
  assert(!JSON.stringify(seen).includes('lost'));
  assert.deepEqual(seen.filter(([n])=>n>=5 && n<16),[
    [5,'','ré'],[6,'','réason'],[8,'雪 🎮 ','réason'],
    [10,'雪 🎮 e\u0301','réason'],[11,'雪 🎮 e\u0301','réason'],[12,'雪 🎮 e\u0301','réason'],
    [15,'event: end','fixed reason']
  ]);
  assert(seen.some(([n,s])=>n===16 && s===answer));
  assert(!saves.some(([,n])=>n>0 && n<16));
  return {seen,saves};
}
(async()=>{
  const read = client.eventReader(2);
  const packet = e=>'id: '+e.seq+'\ndata: '+JSON.stringify(e);
  assert.equal(read(packet(frame(2,'old','duplicate'))), null);
  assert.throws(()=>read(packet(frame(4,'','',{append_to:2}))), /base frame/);
  assert.throws(()=>read(packet(frame(4,[],''))), /Invalid text/);
  assert.equal(read(packet(frame(4,'corrected',''))).content, 'corrected');
  assert.equal(read(packet(frame(4,'ignored',''))), null);
  assert.equal(read(packet(frame(9,'!','',{append_to:4}))).content, 'corrected!');
  // Previews never advance the durable cursor. A new connection starts
  // with a complete checkpoint before receiving any relative text.
  const provisional=client.eventReader(9), data=e=>'data: '+JSON.stringify(e);
  const show=(n,text,extra={})=>data(frame(9,text,'',{preview:n,...extra}));
  assert.equal(provisional(show(1,'draft')).content,'draft');
  assert.equal(provisional(show(1,'duplicate')),null);
  assert.equal(provisional(show(3,'🎮',{append_to:9})).content,'draft🎮');
  assert.throws(()=>provisional(show(4,'bad',{seq:10})), /provisional/);
  assert.throws(()=>provisional(show(4,'bad',{final:true})), /provisional/);
  assert.throws(()=>provisional(show(4,'bad',{kind:'artifact'})), /provisional/);
  assert.equal(provisional(packet(frame(13,'','',{append_to:9}))).content,'draft🎮');
  assert.equal(provisional(data(frame(13,'corrected','',{preview:1}))).content,'corrected');
  assert.equal(provisional(packet(frame(14,'done','',{final:true}))).content,'done');
  const rejoin=client.eventReader(13);
  assert.equal(rejoin(data(frame(13,'corrected','',{preview:1}))).content,'corrected');
  await scenario(false);
  await scenario(true);
  console.log('Dashboard delta, corrections, tool masking and cursor recovery passed.');
})().catch(error=>{console.error(error);process.exitCode=1;});
