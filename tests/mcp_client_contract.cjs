const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const {webcrypto} = require('node:crypto');
global.crypto=webcrypto;global.window={};global.location={origin:'http://127.0.0.1:8765'};
vm.runInThisContext(fs.readFileSync(path.join(__dirname,'../lazyrig/web/client.js'),'utf8'));
const C=window.InferenceClient, tool='mcp_123_scene_abc', serverId='a'.repeat(32);
const defaultServerLimits=Object.freeze({max_tool_rounds:64,max_tool_calls:256,max_tool_calls_per_round:32});
const screenshotName='get_screenshot_of_window_as_image';
const screenshotAlias='mcp_aaaaaaaa_get_screenshot_of_window_as_image_5a949be61efe';
const inventedAlias='mcp_aaaaaaaa_get_screenshot_of_window_as_image_5a949be61eff';
const png='iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVQIHWP4z8DwHwAFgAI/ScLbtAAAAABJRU5ErkJggg==';
function response(value,status=200){return new Response(JSON.stringify(value),{status,headers:{'Content-Type':'application/json'}});}
async function scenario({approval='auto',decision,autoApproveMCP,withImage=false,vision=false,drop=false,stop=false,mixed=false,unknown=false,stopApproval=false,resume=false,concurrent=false,batch=false,secondProvider=false,legacy=false,legacyAttempted=false,toolError=false,rejection,dispatcher=false,chatReply,screenshotAvailable=false,steering,steerDuringGeneration=false,serverLimits={...defaultServerLimits},staleChatSettings={},prepareWorkflow}={}){
 const model={id:'llm',pipeline:vision?'vlm':'llm'},imageModel={id:'im',task:'text-to-image',max_width:1024,max_height:1024,generation:{width:512,height:512}};
 const mcp={tools:[{type:'function',function:{name:tool,parameters:{type:'object',properties:{label:{type:'string'}}}}}],bindings:{[tool]:{server_id:serverId,tool_name:'scene',server_name:'Blender',approval}}};
 if(screenshotAvailable){
   mcp.tools.push({type:'function',function:{name:screenshotAlias,parameters:{type:'object',properties:{}}}});
   mcp.bindings[screenshotAlias]={server_id:serverId,tool_name:screenshotName,server_name:'Blender',approval};
 }
 if(dispatcher){
   mcp.tools[0].function.parameters={type:'object',properties:{tool_name:{type:'string'},toolset_name:{type:'string'},arguments:{type:'object'}}};
   mcp.bindings[tool].tool_name='call_tool';
   mcp.tools.push({type:'function',function:{name:'mcp_describe',parameters:{type:'object'}}});
   mcp.bindings.mcp_describe={server_id:serverId,tool_name:'describe_toolset',server_name:'Unreal',approval};
 }
 const settings={mcp_servers:[serverId],image_model:mixed?'im':'',enhance_prompt:false,...staleChatSettings};
 const secondTool='mcp_456_notes_def',secondId='b'.repeat(32);
 if(secondProvider){
   settings.mcp_servers.push(secondId);
   mcp.tools.push({type:'function',function:{name:secondTool,parameters:{type:'object',properties:{label:{type:'string'}}}}});
   mcp.bindings[secondTool]={server_id:secondId,tool_name:'notes',server_name:'Notes',approval:'ask'};
 }
 const body={model:'llm',messages:[{role:'user',content:'Make a scene'}],tools:[...(mixed?C.imageTools(imageModel,[],false):[]),...mcp.tools]};
 const m={id:'m',content:'',artifacts:[],status:'submitting'},t={messages:[m]};
 m.workflow=C.create({task:'chat',body,settings,models:[model,imageModel],sources:[],user:{content:'Make a scene'},mcp,
   ...(serverLimits===null?{}:{toolLimits:serverLimits})});
 prepareWorkflow?.(m.workflow,serverLimits);
 const submittedTools=[],chatRequests=[],requestIds=[];
 let imagePosts=0;
 const jobs=new Map(),calls=new Map();let chatPosts=0,toolPosts=0,toolExecutions=0,cancelPosts=0,chatCancels=0,polls=0,stopped=false,after,snapshot,legacyMessage;
 const hooks={save:async(thread)=>{const saved=thread.messages[0];if(!snapshot&&saved.workflow.step?.kind==='mcp'&&saved.workflow.step.accepted)snapshot=structuredClone(thread);},render:()=>{if(steering&&!m.steering&&(m.toolCalls?.length||(steerDuringGeneration&&m.workflow.step?.kind==='chat')))m.steering=[structuredClone(steering)];if(stopApproval&&m.toolCalls?.[0]?.status==='approval')stopped=true;},controller:()=>{},
  approval:()=>typeof decision==='function'?decision(m.workflow.step):decision,
  autoApproveMCP,isStopped:()=>stopped,source:async()=>({url:'data:image/png;base64,'+png,width:1,height:1}),fetch:async(path,opts={})=>{
  const data=opts.body?JSON.parse(opts.body):null;
  if(path==='/v1/chat/completions'){
   const id=opts.headers['Idempotency-Key'];if(jobs.has(id))return response({id});chatPosts++;requestIds.push(id);
   chatRequests.push(data);
   if(chatReply)jobs.set(id,chatReply(data,chatPosts));
   else if(chatPosts===1){const calls=[{id:'tool_1',type:'function',function:{name:tool,arguments:'{"label":"Cube"}'}}];if(batch)calls.push({id:'tool_2',type:'function',function:{name:secondProvider?secondTool:tool,arguments:'{"label":"Second cube"}'}});if(mixed)calls.unshift({id:'native_1',type:'function',function:{name:'generate_image',arguments:'{"prompt":"Cube"}'}});jobs.set(id,{choices:[{finish_reason:'tool_calls',message:{role:'assistant',content:'',tool_calls:calls}}]});}
   else{after=data;jobs.set(id,{choices:[{finish_reason:'stop',message:{role:'assistant',content:'Scene ready.'}}]});}
   return response({id});
  }
  if(path==='/v1/images/generations'){
   const id=opts.headers['Idempotency-Key'];if(jobs.has(id))return response({id});imagePosts++;requestIds.push(id);jobs.set(id,{data:[{url:'/artifacts/'+'b'.repeat(32)+'.png'}]});return response({id});
  }
  if(path.startsWith('/api/jobs/')){const id=path.split('/')[3];if(jobs.get(id)?.error_code)return response({id,status:'failed',...jobs.get(id)});
   if(path.endsWith('/cancel')){chatCancels++;return response({id,status:'cancelled'});}return response(path.endsWith('/result')?jobs.get(id):{id,status:'completed',content:'',artifacts:[],compaction_checkpoints:jobs.get(id)?.compaction_checkpoints});}
  if(path==='/api/mcp/calls'){
   toolPosts++;submittedTools.push(data.tool_name);
   if(!Object.values(mcp.bindings).some(binding=>binding.tool_name===data.tool_name)){
     return response({error:{code:'tool_not_found',message:'Tool absent from discovered catalog'}},404);
   }
   assert.equal(data.server_id,secondProvider&&data.tool_name==='notes'?secondId:serverId);if(approval==='ask')assert.equal(data.approved,true);
   if(calls.has(data.id))return response(calls.get(data.id));
   const rejected=rejection?.(data,toolPosts);
   if(rejected?.host)return response({error:{code:'invalid_tool_arguments',message:rejected.message}},400);
   toolExecutions++;requestIds.push(data.id);
   const diagnostic=unknown?'MCP tool call timed out. Remote effects may already exist; inspect the application before a new operation.':null;
   const value={id:data.id,status:stop?'running':unknown?'failed':'completed',execution_unknown:unknown,error:diagnostic,
     error_code:unknown?'mcp_tool_timeout':toolError||rejected?'mcp_tool_error':null,result_source:unknown?'host':'server',timeout_source:unknown?'host_deadline':null,timeout_seconds:60,elapsed_seconds:unknown?60.02:.1,
     result:{content:[{type:'text',text:diagnostic||(rejected?.message||(toolError?'Controlled tool error':'Cube added'))},...(withImage||data.tool_name===screenshotName?[{type:'image',mimeType:'image/png',data:png}]:[])],...(unknown||toolError||rejected?{}:{structuredContent:{count:1}}),isError:Boolean(unknown||toolError||rejected)}};calls.set(data.id,value);
   if(drop&&toolPosts===1)throw new TypeError('lost receipt');
   return response(value);
  }
  if(path.startsWith('/api/mcp/calls/')){
   const id=path.split('/')[4];if(path.endsWith('/cancel')){cancelPosts++;calls.set(id,{id,status:'cancelled',execution_unknown:true,result:{isError:true,content:[{type:'text',text:'Cancelled; remote state unknown'}]}});return response(calls.get(id));}
   polls++;if(stop)stopped=true;return calls.has(id)?response(calls.get(id)):response({error:'missing'},404);
  }
  throw new Error('Unexpected '+path);
 }};
 if(concurrent){const other=structuredClone(t);await Promise.all([C.run(t,m,hooks),C.run(other,other.messages[0],hooks)]);assert.equal(other.messages[0].status,'completed');}
 else await C.run(t,m,hooks);
 if(resume){assert.ok(snapshot);await C.run(snapshot,snapshot.messages[0],hooks);assert.equal(snapshot.messages[0].status,unknown?'interrupted':'completed');}
 if(legacy){
   const old=structuredClone(snapshot),saved=old.messages[0];
   saved.workflow.toolsSuspended=true;saved.workflow.next='chat';
   saved.workflow.step={id:'legacy_explanation',kind:'chat',attempted:legacyAttempted,accepted:legacyAttempted};
   saved.status='running';saved.toolCalls[0].status='failed';saved.toolCalls[0].execution_unknown=true;
   saved.toolCalls[0].resultText='Tool reported an error.\nMCP tool call timed out. Remote effects may already exist; inspect the application before a new operation.';
   await C.run(old,saved,hooks);legacyMessage=saved;
 }
 return {m,t,chatPosts,toolPosts,toolExecutions,cancelPosts,chatCancels,after,polls,legacyMessage,submittedTools,chatRequests,imagePosts,requestIds};
}
function toolResult(name,id,args={}){
 return {choices:[{finish_reason:'tool_calls',message:{role:'assistant',content:'',tool_calls:[
   {id,type:'function',function:{name,arguments:JSON.stringify(args)}}
 ]}}]};
}
function answer(content){
 return {choices:[{finish_reason:'stop',message:{role:'assistant',content}}]};
}
function toolRounds(batches){
 return (_body,round)=>{
   const count=batches[round-1];
   if(count===undefined)return answer('Scene ready.');
   const tool_calls=Array.from({length:count},(_,index)=>{
     const id=`scene_${round}_${index+1}`;
     return {id,type:'function',function:{name:tool,arguments:JSON.stringify({label:id})}};
   });
   return {choices:[{finish_reason:'tool_calls',message:{role:'assistant',content:'',tool_calls}}]};
 };
}
async function checkCompletedBudget(batches,options={}){
 const result=await scenario({chatReply:toolRounds(batches),...options});
 const expectedCalls=batches.reduce((sum,count)=>sum+count,0);
 assert.equal(result.m.status,'completed',result.m.error);
 assert.equal(result.m.content,'Scene ready.');
 assert.equal(result.chatPosts,batches.length+1,'Resumed tabs must use the same chat receipts');
 assert.equal(result.toolExecutions,expectedCalls,'Every requested effect must execute exactly once');
 assert.ok(result.m.toolCalls.every(call=>call.status==='completed'));
 assert.equal(result.chatRequests.at(-1).messages.filter(m=>m.role==='tool').length,expectedCalls);
 assert.equal(new Set(result.requestIds).size,result.requestIds.length,'Chat, image and MCP receipts need distinct identities');
 return result;
}
async function checkRejectedBudget(limits,batches,expectedCalls,reason,options={}){
 const result=await scenario({serverLimits:{...defaultServerLimits,...limits},chatReply:toolRounds(batches),...options});
 assert.equal(result.m.status,'failed','The limit must stop this turn');
 assert.equal(result.m.errorCode,'chat_tool_limit');
 assert.match(result.m.error,reason);
 assert.match(result.m.error,/retain|preserv|kept/i);
 assert.match(result.m.error,/new (?:message|turn)/i);
 assert.equal(result.chatPosts,batches.length);
 assert.equal(result.toolPosts,expectedCalls,'None of the over-budget reply may be dispatched');
 assert.equal(result.m.toolCalls?.length||0,expectedCalls);
 const acceptedHistory=result.m.apiHistory||[];
 assert.equal(acceptedHistory.filter(m=>m.role==='tool').length,expectedCalls);
 assert.equal(acceptedHistory.flatMap(message=>message.tool_calls||[]).length,expectedCalls,
   'Rejected calls must not reappear as unanswered assistant calls in future history');
 assert.ok((result.m.toolCalls||[]).every(call=>call.status==='completed'));
}
async function checkChatBudgets(){
 // These batches hit all three defaults exactly. The final tool-free reply is allowed.
 await checkCompletedBudget([32,...Array(35).fill(4),...Array(28).fill(3)]);
 await checkRejectedBudget({},Array(65).fill(1),64,/round 65.*(?:limit|maximum).*64/i);
 await checkRejectedBudget({},[...Array(7).fill(32),31,2],255,/257 total calls.*(?:limit|maximum).*256/i);
 await checkRejectedBudget({},[1,33],1,/33 calls in this reply.*(?:limit|maximum).*32/i);
 await checkRejectedBudget({max_tool_rounds:2},[1,1,1],2,/round 3.*(?:limit|maximum).*2/i);
 await checkRejectedBudget({max_tool_calls:3},[2,2],2,/4 total calls.*(?:limit|maximum).*3/i);
 await checkRejectedBudget({max_tool_calls_per_round:2},[2,3],2,/3 calls in this reply.*(?:limit|maximum).*2/i);
 // Raise all three limits and resume a second tab from the first accepted MCP call.
 // Stable IDs beyond the old 72-key pool prevent repeated model jobs and scene edits.
 const policy={max_tool_rounds:65,max_tool_calls:257,max_tool_calls_per_round:33};
 await checkCompletedBudget([33,...Array(32).fill(4),...Array(32).fill(3)],{
   serverLimits:policy,staleChatSettings:{max_tool_calls:1},resume:true,
   prepareWorkflow:(_workflow,server)=>{server.max_tool_calls=1;}
 });
 // A later message picks up the server edit. A stale per-chat override cannot raise it.
 await checkRejectedBudget(policy,[2],0,/2 total calls.*(?:limit|maximum).*1/i,
   {staleChatSettings:{max_tool_calls:257}});
 // A turn created by .8 has a fixed array of 32-digit request keys. Preserve actual
 // preassigned receipts in order and extend those identities consistently on reload.
 const oldKeys=Array.from({length:72},(_,i)=>(i+1).toString(16).padStart(32,'0'));
 const legacy=await checkCompletedBudget(Array(20).fill(4),{
   resume:true,prepareWorkflow:workflow=>{
     workflow.requestKeys=[...oldKeys];
     delete workflow.toolLimits;
     // Stale fields from a previously opened settings dialog carry no authority.
     workflow.settings.max_tool_calls=1;
   }
 });
 assert.deepEqual(legacy.requestIds.slice(0,oldKeys.length),oldKeys);
 // Native image and MCP tools share the same admission decision for a reply.
 const mixed=await scenario({mixed:true,serverLimits:{...defaultServerLimits,max_tool_calls_per_round:1}});
 assert.equal(mixed.m.status,'failed');
 assert.equal(mixed.imagePosts,0);
 assert.equal(mixed.toolPosts,0);
 // Invalid persisted input cannot silently remove a cap. A very large valid limit
 // must work for a small request without allocating in proportion to the setting.
 for(const serverLimits of [null,{max_tool_calls:5}]){
   await assert.rejects(()=>scenario({serverLimits,staleChatSettings:{...defaultServerLimits}}),/server did not provide the chat tool limits/i);
 }
 for(const value of [0,-1,1.5,'2','NaN',Number.MAX_SAFE_INTEGER+1]){
   await assert.rejects(()=>scenario({serverLimits:{...defaultServerLimits,max_tool_calls:value}}),/positive whole number/i);
 }
 await checkCompletedBudget([1],{serverLimits:{...defaultServerLimits,max_tool_calls:Number.MAX_SAFE_INTEGER}});
}
async function checkAliasRecovery({screenshotAvailable,earlierRepair=false}){
 // The real server rejects the entire inference job if one model-generated
 // name is undeclared, before the dashboard receives any calls from that job.
 const invalid={error_code:'undeclared_tool',error:'Unsupported tool: '+inventedAlias+'; no tool was executed'};
 const finalText=screenshotAvailable?'Scene built and screenshot inspected.':'Scene built. I could not verify it with a screenshot.';
 function chatReply(body, round){
   if(earlierRepair && round===1)return invalid;
   const afterStart = round - Number(earlierRepair);
   if(afterStart===1)return toolResult(tool,'build',{label:'Drum machine'});
   if(afterStart===2)return invalid;
   if(afterStart===3 && screenshotAvailable && body.tools?.some(t=>t.function.name===screenshotAlias)){
     return toolResult(screenshotAlias,'inspect');
   }
   if(!screenshotAvailable && body.tools?.length)return invalid;
   return answer(finalText);
 }
 const result=await scenario({chatReply,screenshotAvailable,vision:true,drop:true,resume:true});
 assert.equal(result.m.status,'completed',result.m.error);
 assert.equal(result.m.content,finalText);
 const expectedTools=screenshotAvailable?['scene',screenshotName]:['scene'];
 assert.deepEqual([...new Set(result.submittedTools)],expectedTools);
 assert.equal(result.toolExecutions,expectedTools.length,'Replaying a saved earlier step must not duplicate a scene effect');
 const callsBeforeEffect=earlierRepair?2:1;
 const oldEffects=result.chatRequests.slice(callsBeforeEffect).map(body=>body.messages.filter(message=>message.tool_call_id==='build'));
 for(const report of oldEffects){
   assert.equal(report.length,1);
   assert.match(report[0].content,/Cube added/);
 }
 const repair=result.chatRequests[callsBeforeEffect+1];
 assert.ok(repair.tools.some(t=>t.function.name===tool));
 const guidance=repair.messages.filter(m=>typeof m.content==='string').map(m=>m.content).join('\n');
 assert.ok(guidance.includes(screenshotAvailable?screenshotAlias:tool),'Repair needs the precise advertised name in its guidance');
 assert.ok(!repair.tools.some(t=>t.function.name===inventedAlias));
 const last=result.chatRequests.at(-1);
 if(screenshotAvailable){
   const image=last.messages.find(m=>m.role==='tool'&&m.tool_call_id==='inspect');
   assert.ok(image.content.some(part=>part.type==='image_url'&&part.image_url.url==='data:image/png;base64,'+png));
   assert.equal(result.m.toolImages.length,1);
 }else{
   assert.ok(!last.tools?.length,'Final explanation is tool-free after the retry is exhausted');
   assert.ok(result.chatPosts<=5,'A nonexistent function cannot cause an unbounded retry');
   assert.ok(result.m.toolNameWarning);
   assert.match(result.m.apiHistory.at(-1).content,/could not verify/);
 }
}
(async()=>{
 let r=await scenario();assert.equal(r.m.status,'completed');assert.equal(r.m.content,'Scene ready.');assert.equal(r.toolPosts,1);assert.equal(r.chatPosts,2);assert.equal(r.after.messages.find(x=>x.role==='tool').tool_call_id,'tool_1');
 r=await scenario({approval:'ask',decision:'decline'});assert.equal(r.toolPosts,0);assert.equal(r.m.toolCalls[0].status,'denied');assert.match(r.after.messages.find(x=>x.role==='tool').content,/declined/);assert.equal(r.m.toolCalls[0].displayText,'Declined. This tool was not run.');
 r=await scenario({approval:'ask',decision:'approve'});assert.equal(r.toolPosts,1);assert.equal(r.m.status,'completed');
 const allowBlender=id=>id===serverId;
 r=await scenario({approval:'ask',autoApproveMCP:allowBlender,batch:true,drop:true});
 assert.equal(r.toolPosts,2);
 assert.equal(r.toolExecutions,2);
 assert.equal(r.after.messages.filter(message=>message.role==='tool').length,2);
 r=await scenario({approval:'ask',autoApproveMCP:allowBlender,decision:'decline'});
 assert.equal(r.toolPosts,0);
 assert.equal(r.m.toolCalls[0].status,'denied');
 const checkedProviders=new Set();
 r=await scenario({approval:'ask',batch:true,secondProvider:true,
   autoApproveMCP:id=>{checkedProviders.add(id);return allowBlender(id);},
   decision:step=>!allowBlender(step.binding.server_id)&&checkedProviders.has(step.binding.server_id)?'decline':undefined});
 assert.equal(checkedProviders.size,2);
 assert.equal(r.toolExecutions,1);
 assert.deepEqual(r.m.toolCalls.map(call=>call.status),['completed','denied']);
 const captureGuidance = /reuse the latest capture of the same view/;
 r=await scenario({withImage:true,vision:true});assert.equal(r.m.toolImages.length,1);
 const imageParts=r.after.messages.find(x=>x.role==='tool').content;
 assert.match(imageParts.find(part=>part.type==='text').text,captureGuidance);
 assert.ok(imageParts.some(part=>part.type==='image_url'));
 assert.doesNotMatch(r.m.toolCalls[0].displayText,captureGuidance);
 r=await scenario({withImage:true});assert.match(r.after.messages.find(x=>x.role==='tool').content,captureGuidance);
 assert.ok(!JSON.stringify(r.after.messages).includes(png));
 r=await scenario({});assert.doesNotMatch(JSON.stringify(r.after.messages),captureGuidance);
 r=await scenario({toolError:true,withImage:true});assert.doesNotMatch(JSON.stringify(r.after.messages),captureGuidance);assert.equal(r.m.toolImages.length,1);
 r=await scenario({drop:true});assert.equal(r.toolPosts,1);assert.equal(r.m.status,'completed');
 r=await scenario({stop:true});assert.equal(r.m.status,'cancelled');assert.equal(r.cancelPosts,1);assert.equal(r.toolPosts,1);assert.equal(r.chatPosts,1);assert.equal(r.m.toolInterruption.executionUnknown,true);
 r=await scenario({mixed:true,vision:true});assert.equal(r.m.status,'completed');assert.equal(r.toolPosts,1);assert.equal(r.m.artifacts.length,1);assert.ok(r.after.tools.find(x=>x.function.name===tool));assert.ok(r.after.tools.find(x=>x.function.name==='generate_image'));assert.equal(r.after.messages.filter(x=>x.role==='tool').length,2);assert.ok(r.after.messages.find(x=>x.role==='user'&&Array.isArray(x.content)));
 r=await scenario({unknown:true});assert.equal(r.m.status,'interrupted');assert.equal(r.chatPosts,1);assert.equal(r.after,undefined);assert.match(r.m.apiHistory.find(x=>x.role==='tool').content,/Further tools are disabled/);assert.equal(r.toolExecutions,1);assert.equal(r.m.error,null);assert.equal(r.m.toolCalls[0].displayText,'');assert.equal(r.m.toolCalls[0].resultText.match(/MCP tool call timed out\./g).length,1);assert.equal(r.m.toolCalls[0].timeoutSource,'host_deadline');assert.equal(r.m.toolCalls[0].timeoutSeconds,60);
 r=await scenario({approval:'ask',stopApproval:true});assert.equal(r.m.status,'cancelled');assert.equal(r.toolPosts,0);assert.equal(r.cancelPosts,0);
 r=await scenario({resume:true});assert.equal(r.toolPosts,1);assert.equal(r.toolExecutions,1);assert.equal(r.chatPosts,2);
 r=await scenario({concurrent:true});assert.equal(r.toolExecutions,1);assert.equal(r.chatPosts,2);
 r=await scenario({unknown:true,resume:true});assert.equal(r.toolPosts,1);assert.equal(r.chatPosts,1);
 r=await scenario({unknown:true,batch:true});assert.equal(r.toolPosts,1);assert.equal(r.chatPosts,1);assert.equal(r.m.apiHistory.filter(x=>x.role==='tool').length,2);assert.match(r.m.apiHistory.find(x=>x.tool_call_id==='tool_2').content,/Not executed/);
 r=await scenario({unknown:true,legacy:true});assert.equal(r.chatPosts,1);assert.equal(r.chatCancels,0);assert.equal(r.legacyMessage.status,'interrupted');assert.equal(r.legacyMessage.phase,'Tool timed out');
 r=await scenario({unknown:true,legacy:true,legacyAttempted:true});assert.equal(r.chatPosts,1);assert.equal(r.chatCancels,1);assert.equal(r.legacyMessage.status,'interrupted');
 r=await scenario({toolError:true});assert.equal(r.m.status,'completed');assert.equal(r.chatPosts,2);assert.equal(r.m.toolCalls[0].resultSource,'server');assert.equal(r.m.toolCalls[0].displayText,'Controlled tool error');assert.equal(r.m.toolCalls[0].execution_unknown,false);
 r=await scenario({rejection:(_data,n)=>n===1?{host:true,message:'MCP arguments do not match the discovered tool schema at label'}:null,
   chatReply:(body,n)=>n===1?toolResult(tool,'bad',{label:42}):n===2?toolResult(tool,'fixed',{label:'Cube'}):answer('Continued the scene.')});
 assert.equal(r.m.content,'Continued the scene.');assert.equal(r.toolPosts,2);assert.equal(r.toolExecutions,1);
 assert.equal(r.m.toolCalls[0].execution_unknown,false);assert.equal(r.m.toolCalls[0].errorCode,'invalid_tool_arguments');
 const recovery=r.chatRequests[1].messages.at(-1).content;
 assert.match(recovery,/schema at label/);assert.match(recovery,/Input schema:/);assert.match(recovery,/one corrected attempt/);
 assert.doesNotMatch(r.m.toolCalls[0].displayText,/LazyRig recovery/);
 const shortArgs={toolset_name:'editor_toolset.toolsets.scene.SceneTools',tool_name:'get_current_level',arguments:{}};
 const longArgs={...shortArgs,tool_name:'SceneTools.get_current_level'};
 r=await scenario({dispatcher:true,rejection:data=>data.arguments.tool_name===longArgs.tool_name?{message:'Unknown tool SceneTools.SceneTools.get_current_level'}:null,
   chatReply:(body,n)=>{
     if(n===1)return toolResult(tool,'qualified',longArgs);
     if(n===2){assert.match(body.messages.at(-1).content,/only the short operation name/);assert.match(body.messages.at(-1).content,/mcp_describe/);
       return toolResult(tool,'short',shortArgs);}
     if(n===3)return toolResult(tool,'next_action',{...shortArgs,tool_name:'next_operation'});
     return answer('Completed the original workflow.');
   }});
 assert.equal(r.m.content,'Completed the original workflow.');assert.equal(r.toolPosts,3);
 assert.deepEqual(r.m.toolCalls.map(call=>call.status),['failed','completed','completed']);
 r=await scenario({dispatcher:true,rejection:()=>({message:'Unknown tool SceneTools.get_current_level'}),
   chatReply:(body,n)=>{
     if(n<3)return toolResult(tool,'attempt_'+n,longArgs);
     assert.deepEqual(body.tools,[]);return toolResult(tool,'must_not_run',shortArgs);
   }});
 assert.equal(r.toolPosts,2);assert.equal(r.m.status,'completed');assert.match(r.m.content,/rejected the corrected call/);
 assert.ok(r.m.apiHistory.every(m=>!m.tool_calls?.some(call=>call.id==='must_not_run')));
 r=await scenario({unknown:true,mixed:true});assert.equal(r.m.status,'interrupted');assert.equal(r.m.artifacts.length,1);assert.equal(r.chatPosts,1);
 // Run the actual history builder without a DOM. Every effect identity must
 // survive interrupted turns, including a late unknown result past call 32.
 const chatSource=fs.readFileSync(path.join(__dirname,'../lazyrig/web/chat.js'),'utf8');
 const checkpoint={id:'a'.repeat(64),summary:'Plain summary <not markup>',summarized_messages:17,merged_previous:false};
 const preview=await scenario({chatReply:()=>({...answer('Done.'),compaction_checkpoints:[checkpoint,checkpoint]})});
 assert.deepEqual(preview.m.compactionCheckpoints,[checkpoint]);
 assert.equal(JSON.parse(JSON.stringify(preview.t)).messages[0].compactionCheckpoints[0].summary,checkpoint.summary);
 const dividerSource=chatSource.slice(chatSource.indexOf('  function compactionHTML('),chatSource.indexOf('  function renderMessages('));
 const divider=vm.runInNewContext(dividerSource+';compactionHTML',{
   esc:value=>String(value).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;').replaceAll('"','&quot;'),fmt:String});
 const collapsed=divider({task:'chat',compactionCheckpoints:[checkpoint]},new Set());
 assert.match(collapsed,/>Context compacted</);
 assert.doesNotMatch(collapsed,/\sopen\s*\>/);
 assert.match(collapsed,/&lt;not markup&gt;/);
 assert.match(divider({task:'chat',compactionCheckpoints:[checkpoint]},new Set([checkpoint.id])),/\sopen\s*\>/);
 assert.doesNotMatch(divider({task:'chat'},new Set()),/Context compacted/);
 // Run the real picker classifiers and media checks used by requestBody, without DOM setup.
 function chatSection(start,end){
   const lo=chatSource.indexOf(start),hi=chatSource.indexOf(end,lo+1);
   assert.ok(lo>=0&&hi>lo,'Missing chat section: '+start);
   return chatSource.slice(lo,hi);
 }
 const historySource=chatSection('  const isPicture=','  const imageMimes=')+
   chatSection('  function checkMedia(','  async function addFiles(')+
   chatSection('  function requestHistory(','  async function send(');
 const settings={system_prompt:'',image_model:'',thinking:'',max_tokens:'',temperature:'',top_p:'',top_k:'',min_p:'',presence_penalty:'',repetition_penalty:'',seed:''};
 const historyState={models:[{id:'qwen',long_context:{enabled:false}}]};
 const history=vm.runInNewContext(historySource+';requestBody',{InferenceClient:window.InferenceClient,state:historyState,chatSettings:()=>settings,selectedModelInfo:()=>({pipeline:'llm'})});
 const visionHistory=vm.runInNewContext(historySource+';requestBody',{InferenceClient:window.InferenceClient,state:historyState,chatSettings:()=>settings,selectedModelInfo:()=>({pipeline:'vlm'})});
 const imageTurn={role:'user',task:'chat',content:'',attachments:[{url:'data:image/png;base64,ZmFrZQ=='}]};
 const savedImage={task:'chat',model:'qwen',messages:[imageTurn,{role:'assistant',task:'chat',content:'',status:'interrupted',compactionCheckpoints:[checkpoint]}]};
 const withImage=visionHistory(savedImage,imageTurn);
 assert.deepEqual(JSON.parse(JSON.stringify(withImage.messages[0].content)),[{type:'image_url',image_url:{url:imageTurn.attachments[0].url}}]);
 assert.deepEqual([...withImage.context_checkpoint_ids],[checkpoint.id]);
 historyState.models[0].long_context.enabled=true;
 const coldBody=visionHistory(savedImage,imageTurn);
 assert.equal(coldBody.auto_compact,false);
 assert.equal(coldBody.context_checkpoint_ids,undefined);
 historyState.models[0].long_context.enabled=false;
 // A rejected upload cannot poison the next request. A valid image attached
 // to a failed inference, or a failure on an older source, must remain.
 const rejectedUpload={role:'assistant',task:'chat',status:'failed',error:'Image 1 in message 1: Unsupported image format: BMP.'};
 const retryAfterRejection={task:'chat',model:'qwen',messages:[imageTurn,rejectedUpload,{role:'user',task:'chat',content:'replacement'}]};
 assert.equal(visionHistory(retryAfterRejection).messages.length,1);
 rejectedUpload.workflow={step:{accepted:true}};
 assert.equal(visionHistory(retryAfterRejection).messages.length,3);
 rejectedUpload.workflow={step:{accepted:false,body:{messages:[{role:'user',content:'other'},{role:'user',content:[{type:'image_url',image_url:{url:imageTurn.attachments[0].url}}]}]}}};
 assert.equal(visionHistory(retryAfterRejection).messages.length,3);
 // Simulate reopening an existing chat from its saved JSON.
 for(const status of ['failed','cancelled','interrupted']){
   const saved=JSON.parse(JSON.stringify({task:'chat',model:'qwen',messages:[
     {role:'user',task:'chat',content:'Use this road reference',attachments:[{url:'/api/artifacts/road-reference.png'}]},
     {role:'assistant',task:'chat',status,content:'partial output',reasoning:'partial reasoning',
       apiHistory:[{role:'assistant',content:'partial API history'}]},
     {role:'user',task:'chat',content:'continue'}]}));
   const body=visionHistory(saved);
   assert.deepEqual(JSON.parse(JSON.stringify(body.messages[0])),{role:'user',content:[
     {type:'text',text:'Use this road reference'},{type:'image_url',image_url:{url:'/api/artifacts/road-reference.png'}}]});
   assert.equal(body.messages.length,3);
   assert.equal(body.messages[1].role,'assistant');
   if(status==='cancelled'){
     assert.equal(body.messages[1].content,'partial output\n\n[This reply was stopped before completion.]');
   }else{
     assert.match(body.messages[1].content,/ended before completion/);
     assert.doesNotMatch(JSON.stringify(body.messages),/partial output/);
   }
   assert.equal(body.messages.at(-1).content,'continue');
   assert.doesNotMatch(JSON.stringify(body.messages),/partial reasoning|partial API history/);
   saved.messages.at(-1).content='papanata';
   const arbitrary=visionHistory(saved);
   assert.equal(arbitrary.messages.at(-1).content,'papanata');
   assert.equal(JSON.stringify(arbitrary.messages.slice(0,-1)),JSON.stringify(body.messages.slice(0,-1)));
   saved.messages[0].attachments=[];
   assert.equal(history(saved).messages[0].content,'Use this road reference');
 }
 const stopped=(extra={})=>history({task:'chat',model:'llm',messages:[
   {role:'user',task:'chat',content:'Tell me a story.'},
   {role:'assistant',task:'chat',status:'cancelled',content:'Visible sentence.<tool_call>NEVER_REPLAY',...extra},
   {role:'user',task:'chat',content:'Continue.'}]}).messages;
 const stoppedText=stopped({status:'interrupted',stopRequested:true});
 assert.equal(stoppedText[1].content,'Visible sentence.\n\n[This reply was stopped before completion.]');
 for(const extra of [{apiMessage:{tool_calls:[{id:'UNFINISHED'}]}},{content:'{"name":"UNFINISHED"'}]){
   const unsafe=stopped(extra);
   assert.match(unsafe[1].content,/ended before completion/);
   assert.doesNotMatch(JSON.stringify(unsafe),/NEVER_REPLAY|UNFINISHED|Visible sentence/);
 }
 const effects=Array.from({length:256},(_,i)=>({id:'saved_call_'+i,server:'Blender',name:'execute',status:i===255?'interrupted':'completed',arguments:{code:'x'.repeat(5000)},resultText:'r'.repeat(10000),execution_unknown:i===255}));
 for(const status of ['failed','cancelled','interrupted']){
   const body=history({task:'chat',model:'llm',messages:[{role:'user',task:'chat',content:'Create objects'},{role:'assistant',task:'chat',status,toolCalls:effects,apiHistory:[{role:'assistant',tool_calls:[{id:'unanswered'}]}]},{role:'user',task:'chat',content:'What happened?'}]});
   assert.equal(body.messages.length,3);assert.match(body.messages[1].content,/saved_call_255/);assert.match(body.messages[1].content,/"execution_unknown":true/);assert.match(body.messages[1].content,/Do not repeat/);assert.ok(body.messages.every(m=>!m.tool_calls));
 }
 await checkAliasRecovery({screenshotAvailable:true});
 await checkAliasRecovery({screenshotAvailable:true,earlierRepair:true});
 await checkAliasRecovery({screenshotAvailable:false});
 // Render real saved tool-round text independently of the live reply.
 const renderSource=fs.readFileSync(path.join(__dirname,'../lazyrig/web/chat.js'),'utf8');
 const start=renderSource.indexOf('  function toolRoundText(');
 const end=renderSource.indexOf('  function renderMessageBody(',start);
 assert.ok(start>=0&&end>start,'Tool narration renderer is available');
 const nodes=[];
 const narration={children:nodes,append(node){nodes.push(node);}};
 const row={querySelector(selector){assert.equal(selector,'.message-tool-narration');return narration;}};
 const {toolRoundText,finalMessageText,renderToolRoundText}=vm.runInNewContext(
   renderSource.slice(start,end)+';({toolRoundText,finalMessageText,renderToolRoundText})',{
     document:{createElement:()=>({})},markdown:text=>text.replaceAll('<','&lt;')
   });
 const first=toolResult(tool,'narration_1');
 first.choices[0].message.content='I’ll check the scene first.';
 const second=toolResult(tool,'narration_2');
 second.choices[0].message.content='The scale looks wrong. <tool_call raw syntax';
 first.choices[0].message.reasoning_content='Not for the transcript';
 const completed=await scenario({resume:true,chatReply:(_body,round)=>[first,second,answer('Scene checked.')][round-1]});
 const saved=JSON.parse(JSON.stringify({...completed.m,role:'assistant',task:'chat'}));
 const previous=['I’ll check the scene first.','The scale looks wrong.'];
 assert.deepEqual(Array.from(toolRoundText(saved)),previous);
 assert.equal(finalMessageText(saved,previous),'Scene checked.');
 renderToolRoundText(row,previous.slice(0,1));
 const selected=nodes[0];
 renderToolRoundText(row,previous);
 assert.equal(nodes[0],selected,'Already rendered prose stays mounted');
 assert.deepEqual(nodes.map(node=>node.innerHTML),previous);
 assert.equal(finalMessageText({...saved,content:previous[1],apiHistory:[second.choices[0].message]},previous),'');
 assert.deepEqual(Array.from(toolRoundText({...saved,apiHistory:[
   {...first.choices[0].message,content:'{"name":"raw tool"}'},
   {role:'assistant',content:'Unfinished draft outside a tool round'},
   {role:'tool',content:'Not assistant narration'}
 ]})),[]);
 assert.deepEqual(Array.from(toolRoundText({role:'assistant',task:'chat'})),[]);
 const steer={id:'steer-fixture',status:'queued',text:'Keep the original car.',attachments:[{name:'Markup.png',url:'data:image/png;base64,'+png}]};
 const steerCase=await scenario({vision:true,resume:true,steering:steer});
 assert.equal(steerCase.m.status,'completed');
 assert.equal(steerCase.m.steering[0].status,'applied');
 assert.equal(steerCase.toolExecutions,1,'Steering and resume do not repeat tools');
 assert.ok(steerCase.chatRequests[0].messages.every(m=>!JSON.stringify(m).includes(steer.text)));
 assert.equal(steerCase.chatRequests[1].messages.at(-2).role,'tool');
 assert.deepEqual(steerCase.chatRequests[1].messages.at(-1),{role:'user',content:[
   {type:'text',text:steer.text},{type:'image_url',image_url:{url:steer.attachments[0].url}}]});
 assert.equal(steerCase.m.apiHistory.filter(m=>m.role==='user'&&JSON.stringify(m.content).includes(steer.text)).length,1);
 const uncertain=await scenario({vision:true,unknown:true,steering:steer});
 assert.equal(uncertain.m.steering[0].status,'queued','An uncertain tool must not send steering automatically');
 assert.equal(uncertain.chatPosts,1);
 const plain=await scenario({steering:{...steer,attachments:[]},steerDuringGeneration:true,
   chatReply:(_body,round)=>answer(round===1?'Original response.':'Follow-up processed.')});
 assert.equal(plain.m.steering[0].previousReply,'Original response.');
 assert.equal(plain.m.steering[0].status,'applied');
 assert.equal(plain.m.content,'Follow-up processed.');
 assert.deepEqual(plain.chatRequests[1].messages.slice(-2),[
   {role:'assistant',content:'Original response.'},{role:'user',content:steer.text}]);
 assert.equal(plain.toolExecutions,0);

 await checkChatBudgets();
 console.log('PASS MCP client workflow scenarios, including configurable tool limits and resuming long turns.');
})().catch(e=>{console.error(e);process.exit(1);});
