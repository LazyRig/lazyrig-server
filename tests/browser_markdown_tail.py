"""Compare every live prefix with a clean Markdown parse in the real Chat document."""
import argparse
import copy
import json
import os
from pathlib import Path
import random
import sys
import tempfile
import threading
from contextlib import ExitStack
from http.server import ThreadingHTTPServer
from urllib.parse import urlsplit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from playwright.sync_api import expect, sync_playwright
from lazyrig.server import handler
from support import DEFAULT, Service


def corpus():
    yield 'Intro\n\n\n\n## Title\nRead [this](https://example.org/).\n\n\nTail'
    yield '\n\n\nTail\n\n\n\n```py\nif a < b: print(3)\n```\n\nDone'
    yield 'A\r\n\r\nB\n\n```\n\na\n\n``````lang\n**x**\n```end'
    yield 'e\u0301\u200d\U0001f600\n\n**partial** [x](https://x.org) `tes`\n\n\0'
    yield 'A\n\n<img src=x onerror="alert(1)">\n\n[x](javascript:bad)\n\n<script>bad</script>'
    yield 'foo\n\n### header\n#second line\n\n`````````\n<tool_call>\n```'
    yield '<a href="test">\n\n`**bad`end**\n\n**foo`bar**z`'
    yield 'A\n\n***[foo** z](https://test)\n\nZ'
    yield '## x\n\n\n```unfinished\n\n``\n\nnext'
    choices = ['a', ' x ', '\n', '\r', '\r\n', '\n\n', '\n\n\n', '`', '``', '```',
               '**', '*', ' ', '# ', '### ', 'Ω', '🌙', 'e\u0301', '\0', '<', '>', 'https://x',
               '[url](https://test.invalid/)', '[', '](', ')', '🇮🇹', '"', '&amp;', '\\', '<hr>']
    rng = random.Random(417237)
    for _ in range(240):
        yield ''.join(rng.choices(choices, k=36))


CHECKS = r"""async cases => {
  const {renderMessageBody, bindCodeCopy, reference} = window.renderFixture;
  const row=document.createElement('article'), fresh=document.createElement('div');
  row.innerHTML='<div class="message-card"><div class="message-body"></div></div>';
  const target=row.querySelector('.message-body');
  const check=(ok,hint)=>{if(!ok)throw Error(hint);};
  let count=0;
  function render(value){
    renderMessageBody(row,{role:'assistant'},value);
    fresh.innerHTML=reference(value);
    if (target.innerHTML!==fresh.innerHTML)
      throw Error(JSON.stringify({value,actual:target.innerHTML,expected:fresh.innerHTML}).slice(0,2500));
    if(target.querySelector('script,img,iframe,[onerror]'))throw Error('unsafe element');
    // A half-typed host may still be unparsable. Check the actual href scheme.
    if([...target.querySelectorAll('a')].some(a=>!/^https?:\/\//.test(a.getAttribute('href'))))throw Error('unsafe link');
    count++;
  }
  for(const value of cases){
    render('');
    for(let i=1;i<=value.length;i++)render(value.slice(0,i));
    for(let i=1;i<=value.length;i+=7)render(value.slice(0,i));
    render(value+'\n\nFinished');
    render('correction\n\n'+value);
    render('correction\n\nshort');
  }
  render('First\n\nPending');
  const first=target.firstElementChild;
  render('First\n\nPending\n\nAlmost');
  const second=target.children[1];
  render('First\n\nPending\n\nAlmost **done**');
  check(first===target.firstElementChild && second===target.children[1], 'final paragraphs replaced');
  render('Corrected\n\nPending\n\nAlmost **done**');
  check(first!==target.firstElementChild,'correction lost');
  const fence='Title\n\n```js\nconst θ = 7;\n```';
  render(fence);
  bindCodeCopy(row);
  const pre=target.querySelector('pre'), button=pre.querySelector('button');
  render(fence+'\n\nNow one more line');
  bindCodeCopy(row);
  check(pre===target.querySelector('pre'),'closed code replaced');
  button.click();
  await new Promise(r=>setTimeout(r,0));
  check(window.copiedText==='const θ = 7;\n','copy mismatch');
  // The user's transient feedback must not reset on further progress.
  renderMessageBody(row,{role:'assistant'},fence+'\n\nNow one more line!');
  bindCodeCopy(row);
  check(button===target.querySelector('button') && button.classList.contains('copied'),'copy feedback lost');
  renderMessageBody(row,{role:'user'},'<img>\n**raw**');
  check(target.innerHTML==='&lt;img&gt;<br>**raw**','user content parsed as markdown');
  return {comparisons:count,inputs:cases.length,prefix_identity:true,correction:true,code_copy:true};
}"""


# Drive the actual presentation code without relying on OS frame timing.
BURSTS = r"""() => {
  const {stageReply, renderReply} = window.renderFixture;
  const row=document.createElement('article');
  row.innerHTML='<div class="message-card"><div class="message-body"></div></div>';
  document.body.append(row);
  const body=row.querySelector('.message-body');
  const frame=window.requestAnimationFrame, clock=performance.now.bind(performance);
  const queue=[];
  let now=100;
  window.requestAnimationFrame=cb=>queue.push(cb);
  performance.now=()=>now;
  const check=text=>{if(body.renderedText!==text)throw Error('Expected '+text+' got '+body.renderedText);};
  const tick=ms=>{now+=ms;queue.splice(0).forEach(fn=>fn(now));};
  const message={role:'assistant',status:'running'};
  function batch(...values){
    values.forEach((text,i)=>{message.content=text;stageReply(message,i>0);});
    renderReply(row,message,message.content);
  }
  try{
    batch('🌙','🌙 α','🌙 αβ');
    check('🌙');
    if(message.content!=='🌙 αβ')throw Error('Delayed canonical response');
    tick(34);check('🌙 α');tick(33);check('🌙 αβ');
    batch('🌙 αβ first','🌙 αβ first second');
    batch('corrected');tick(90);check('corrected');
    batch('corrected A','corrected AB','corrected ABC');
    tick(150);check('corrected ABC');
    batch('corrected ABC a','corrected ABC ab');
    message.stopRequested=true;
    tick(1);check('corrected ABC ab');
    message.stopRequested=false;
    batch('1','12','123','1234','12345');
    check('12345');
    batch('123456','1234567');
    stageReply();message.content='final';renderReply(row,message,message.content);
    tick(180);check('final');
    if(queue.length)throw Error('Stale presentation work');
    return true;
  }finally{
    window.requestAnimationFrame=frame;
    performance.now=clock;
    row.remove();
  }
}"""


def main(args):
    with ExitStack() as stack:
        tmp = stack.enter_context(tempfile.TemporaryDirectory())
        config = copy.deepcopy(DEFAULT)
        config.update(data_dir=tmp,terminal_metrics=False)
        service = Service(config, restore=False)
        stack.callback(service.close)
        http = ThreadingHTTPServer(('127.0.0.1',0),handler(service))
        thread = threading.Thread(target=http.serve_forever,args=(.04,),daemon=True)
        thread.start()
        stack.callback(http.server_close)
        stack.callback(thread.join)
        stack.callback(http.shutdown)
        origin = f'http://127.0.0.1:{http.server_port}/'
        base = Path(__file__).resolve().parents[1]
        source = (base/'lazyrig/web/chat.js').read_text(encoding='utf-8')
        reference = 'markdown'
        extra = ''
        if args.reference:
            original = args.reference.read_text(encoding='utf-8')
            extra = original[original.index('  function markdown('):original.index('  function bindCodeCopy(')]
            extra = extra.replace('function markdown(', 'function originalMarkdown(', 1)
            reference = 'originalMarkdown'
        marker = '  const initialized=initialize();'
        assert source.count(marker)==1
        # Expose only the caller's private functions in this disposable page.
        exposure = 'window.renderFixture={stageReply,renderReply,renderMessageBody,bindCodeCopy,reference:'+reference+'};'
        source = source.replace(marker, extra + exposure + marker)
        api = stack.enter_context(sync_playwright())
        browser = api.chromium.launch(headless=True,executable_path=os.environ.get('CHROMIUM_EXECUTABLE'),
                                      args=['--disable-gpu','--disable-background-networking'])
        stack.callback(browser.close)
        page = browser.new_page()
        errors=[]
        page.on('pageerror',lambda e: errors.append(str(e)))
        page.add_init_script("Object.defineProperty(navigator,'clipboard',{value:{writeText:async text=>{window.copiedText=text;}}})")
        def route(r):
            if not r.request.url.startswith(origin):
                r.abort()
            elif urlsplit(r.request.url).path.endswith('/chat.js'):
                r.fulfill(content_type='application/javascript',body=source)
            else:
                r.continue_()
        page.route('**/*',route)
        page.goto(origin,wait_until='domcontentloaded')
        expect(page.locator('#connection')).to_have_text('Server online')
        page.locator('nav [data-view="chat"]').click()
        observed=page.evaluate(CHECKS,list(corpus()))
        observed["committed_bursts"]=page.evaluate(BURSTS)
        assert not errors,errors
        observed.update(browser=browser.version,seed=417237,reference=reference,page_errors=errors)
        if args.output:
            args.output.write_text(json.dumps(observed,indent=2)+'\n',encoding='utf-8')
        print(observed,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path)
    parser.add_argument('--reference',type=Path)
    main(parser.parse_args())
