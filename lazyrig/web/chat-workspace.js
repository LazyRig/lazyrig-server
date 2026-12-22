'use strict';
// Chat owns the data and the request lifecycle. Resizing, maximizing and
// opening a drawer keep the transcript, composer and selected text in place.
window.ChatWorkspace=({modelsFor,selectModel,thread,more,history,setHistory,saveTop,restoreTop,resize})=>{
  const workspace=$('.chat-workspace'),box=$('.chat-layout'),input=$('#chat-prompt');
  const log=$('#chat-messages'),edge=$('#chat-edge'),bar=$('.chat-toolbar');
  const task=$('#chat-task'),model=$('#chat-model'),setup=$('#chat-setup');
  const maximize=$('#chat-maximize'),moreDialog=$('#chat-more-dialog');
  const sheet=$('#chat-setup-dialog'),apply=$('#chat-apply');
  let edgeTop=0,previousHistory=false,modelDraft,taskDraft;
  const visible=()=>document.body.classList.contains('chat-open');
  const fullscreen=()=>document.body.classList.contains('maximized');
  const text=(node,value)=>{if(node.textContent!==value)node.textContent=value;};
  function caption(){
    const t=thread(),m=state?.models.find(o=>o.id===model.value);
    const label=m?.name||model.selectedOptions[0]?.textContent||'Choose a model';
    text(setup.querySelector('b'),label);
    text(setup.querySelector('.setup-caption span'),task.selectedOptions[0]?.textContent||'');
    text(setup.querySelector('.setup-caption span+span'),t?' · '+t.title:'');
    const dot=setup.querySelector('.model-state-dot');
    dot.hidden=!m;
    dot.dataset.state=$('#chat-model-dot').dataset.state||'';
    setup.disabled=task.disabled||model.disabled;
    setup.setAttribute('aria-description',[label,$('#chat-model-state').textContent,task.selectedOptions[0]?.textContent,t?.title].filter(Boolean).join(' · '));
    if(moreDialog.open)moreInfo();
  }
  function moreInfo(){
    text($('#chat-more-title'),thread()?.title||'Chat');
    text($('#chat-more-info'),[setup.querySelector('b').textContent,$('#chat-model-state').textContent].filter(Boolean).join(' · '));
    for(const action of moreDialog.querySelectorAll('[data-chat-action]')){
      const target=document.getElementById(action.dataset.chatAction);
      action.disabled=target?target.disabled:!thread();
    }
  }
  $('#chat-more').onclick=()=>{moreInfo();UI.open(moreDialog);};
  for(const item of $$('[data-chat-action]'))item.onclick=()=>{
    UI.close(item.closest('dialog'));
    if(item.dataset.chatAction==='actions')more($('#chat-more'));
    else document.getElementById(item.dataset.chatAction).click();
  };
  function choices(){
    const list=modelsFor(taskDraft),selected=modelDraft[taskDraft];
    if(!list.some(m=>m.id===selected))modelDraft[taskDraft]=list[0]?.id;
    const field=$('#setup-models');
    field.replaceChildren();
    for(const b of $$('#setup-tasks button'))b.setAttribute('aria-pressed',String(b.value===taskDraft));
    for(const m of list){
      const choice=document.createElement('button'),entry=document.createElement('span'),sub=document.createElement('small');
      choice.type='button';choice.value=m.id;
      const status=state.scheduler.states[m.id]||'unloaded';
      entry.textContent=m.name||m.id;
      sub.textContent=[status,m.device||'Automatic'].join(' · ');
      entry.append(sub);
      const dot=document.createElement('i');dot.className='model-state-dot';dot.dataset.state=status;
      choice.append(dot,entry);choice.insertAdjacentHTML('beforeend',UI.icon('check'));
      choice.setAttribute('aria-pressed',String(m.id===modelDraft[taskDraft]));
      choice.onclick=()=>{
        modelDraft[taskDraft]=m.id;
        for(const b of field.children)b.setAttribute('aria-pressed',String(b===choice));
      };
      field.append(choice);
    }
    if(!list.length)field.textContent='No compatible models. Add one in Models.';
    apply.disabled=!list.length||model.disabled||task.disabled;
  }
  for(const option of task.options){
    const button=document.createElement('button');
    button.type='button';button.value=option.value;
    button.textContent=({chat:'Chat',image:'Generate',edit:'Edit'})[option.value]||option.textContent;
    button.setAttribute('aria-label',option.textContent);
    button.onclick=()=>{taskDraft=option.value;choices();};
    $('#setup-tasks').append(button);
  }
  setup.onclick=()=>{
    taskDraft=task.value;modelDraft={[taskDraft]:model.value};
    text(sheet.querySelector('.panel-heading p'),thread()?.title||'');
    choices();UI.open(sheet);
  };
  apply.onclick=()=>{
    const chosen=modelDraft[taskDraft];
    if(task.disabled||model.disabled||!modelsFor(taskDraft).some(m=>m.id===chosen)){choices();return;}
    UI.close(sheet);
    if(task.value!==taskDraft||model.value!==chosen)selectModel(taskDraft,chosen);
  };
  // Native scrollbar input can precede its scroll event. Do not let a
  // simultaneous token overwrite that position or move a thumb under drag.
  let edgeTimer;
  function readEdge(){
    if(Math.abs(edge.scrollTop-edgeTop)<=.5)return;
    edgeTop=edge.scrollTop;
    log.scrollTop=edgeTop;
    saveTop();
    clearTimeout(edgeTimer);
    edgeTimer=setTimeout(()=>{edgeTimer=undefined;syncEdge();},150);
  }
  function syncEdge(){
    if(!visible())return;
    readEdge();
    const top=log.scrollTop,range=Math.max(0,log.scrollHeight-log.clientHeight);
    const height=(edge.clientHeight+range)+'px';
    if((!edgeTimer||top>edge.scrollHeight-edge.clientHeight)&&edge.firstElementChild.style.height!==height)edge.firstElementChild.style.height=height;
    edge.classList.toggle('has-overflow',range>1);
    log.classList.toggle('more-above',top>1);
    log.classList.toggle('more-below',range-top>1);
    if(Math.abs(edge.scrollTop-top)>.5)edge.scrollTop=top;
    edgeTop=edge.scrollTop;
  }
  edge.addEventListener('scroll',readEdge,{passive:true});
  log.addEventListener('scroll',syncEdge,{passive:true});
  function fit(){
    if(!visible())return;
    const pane=workspace.getBoundingClientRect(),header=document.querySelector('body>header').getBoundingClientRect();
    const top=bar.getBoundingClientRect().bottom,end=$('#chat-composer').getBoundingClientRect().top;
    const frame=document.body.getBoundingClientRect();
    for(const [name,value] of Object.entries({
      'thread-to-top':pane.top-frame.top,'thread-to-right':frame.right-pane.right,
      'thread-to-bottom':frame.bottom-pane.bottom,'edge-start':header.height?header.bottom-frame.top:top-frame.top,
      'transcript-top':top-frame.top,'transcript-bottom':frame.bottom-end
    })){
      const px=Math.max(0,value).toFixed(2)+'px';
      if(workspace.style.getPropertyValue('--'+name)!==px)workspace.style.setProperty('--'+name,px);
    }
    syncEdge();
    // Display the shorter hint on narrow screens without changing the action.
    const short=workspace.clientWidth<=560;
    if(input.title!==input.dataset.hint)input.title=input.dataset.hint||'';
    const prompt=short?'Message…':input.title;
    if(input.placeholder!==prompt)input.placeholder=prompt;
  }
  // The rail and the history drawer change at different viewport widths. Keep
  // the composer rows and transcript spacing independent of the new side gutters.
  const stacked=matchMedia('(729px <= width <= 760px), (827px <= width <= 1120px), (1201px <= width <= 1250px), (width >= 1280px)');
  const roomy=matchMedia('(966px <= width <= 1000px), (1084px <= width <= 1120px), (width >= 1443px)');
  function dock(){
    const open=!$('#chat-history').hidden,drawer=history();
    const single=fullscreen()||(!open&&!drawer);
    const width=single?workspace.clientWidth:0;
    box.classList.toggle('stacked-composer',single?width>=701:stacked.matches);
    box.classList.toggle('roomy-messages',single?width>=840:roomy.matches);
    box.classList.toggle('drawer-open',drawer&&open);
    workspace.inert=open&&drawer;
    const home=$(open?'#chat-new-home':'#chat-new-quick'),button=$('#chat-new');
    if(button.parentNode!==home)home.append(button);
  }
  function switchSize(max){
    const old=saveTop(),editing=document.activeElement===input;
    const selection=[input.selectionStart,input.selectionEnd,input.selectionDirection];
    if(max)previousHistory=!$('#chat-history').hidden;
    document.body.classList.toggle('maximized',max);
    maximize.title=max?'Restore chat':'Maximize chat';
    maximize.setAttribute('aria-label',maximize.title);
    setHistory(!max&&!history()&&previousHistory);
    resize();fit();restoreTop(old);
    if(editing){input.focus({preventScroll:true});input.setSelectionRange(...selection);}
    else if(visible())maximize.focus({preventScroll:true});
  }
  maximize.onclick=()=>switchSize(!fullscreen());
  function keyboard(){
    const body=document.body,vv=window.visualViewport;
    const typing=visible()&&document.activeElement===input&&!document.querySelector('dialog[open]')&&matchMedia('(max-width:1120px)').matches;
    const shrink=typing&&vv&&Math.abs(vv.scale-1)<.01&&innerHeight-vv.height>70;
    const hide=!!(typing&&(shrink||matchMedia('(pointer:coarse)').matches||innerHeight<520));
    if(hide===body.classList.contains('chat-typing')&&!shrink&&!body.style.getPropertyValue('--visible-frame'))return;
    const old=saveTop();
    body.classList.toggle('chat-typing',hide);
    for(const [key,val] of [['--visible-frame',vv?.height],['--keyboard-top',vv?.offsetTop]]){
      if(shrink)body.style.setProperty(key,Math.floor(val)+'px');else body.style.removeProperty(key);
    }
    resize();fit();restoreTop(old);
  }
  // Moving focus out of the editor mustn't move Send out from under a tap.
  // Wait for the activation to complete before restoring the two bars.
  let pendingFrame;
  function scheduleKeyboard(){
    cancelAnimationFrame(pendingFrame);
    pendingFrame=requestAnimationFrame(keyboard);
  }
  workspace.addEventListener('pointerdown',event=>{
    if(event.button===0&&document.activeElement===input&&document.body.classList.contains('chat-typing')&&
       event.target.closest('button'))event.preventDefault();
  });
  document.addEventListener('focusin',scheduleKeyboard);
  document.addEventListener('focusout',scheduleKeyboard);
  window.addEventListener('resize',scheduleKeyboard);
  window.visualViewport?.addEventListener('resize',scheduleKeyboard);
  window.visualViewport?.addEventListener('scroll',scheduleKeyboard);
  const observer=new ResizeObserver(()=>{
    if(!visible())return;
    const old=saveTop();fit();restoreTop(old);
  });
  for(const el of [box,workspace,bar,$('.chat-composer-area'),document.body])observer.observe(el);
  function hide(){if(fullscreen())switchSize(false);keyboard();}
  return {caption,dock,fit,syncEdge,hide};
};
