"""Exercise batch history actions through the real dashboard on disposable profiles.

Run with Playwright and Chromium. Only synthetic conversations and a loopback
LazyRig service are used. No native worker, public endpoint or user data.
"""
import copy
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
from http.server import ThreadingHTTPServer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from playwright.sync_api import expect, sync_playwright
from lazyrig.server import handler
from support import DEFAULT, Service

SEED = """async ([count, unfiled, current]) => {
  const put=(name,content)=>new Promise((resolve,reject)=>{
    const open=indexedDB.open(name);
    open.onupgradeneeded=()=>{for(const key in content)open.result.createObjectStore(key,{keyPath:'id'});};
    open.onerror=()=>reject(open.error);
    open.onsuccess=()=>{
      const db=open.result,tx=db.transaction(Object.keys(content),'readwrite');
      for(const name in content)for(const item of content[name])tx.objectStore(name).put(item);
      tx.oncomplete=()=>{db.close();resolve();};tx.onabort=()=>reject(tx.error);
    };
  });
  const folders=[],threads=[],pad=i=>String(i).padStart(2,'0');
  function add(id,folderId,title){
    const settings={mcp_servers:[]};
    threads.push({id,title,folderId,created:100,updated:100,task:'chat',model:'qwen-chat',
      draft:'Draft '+id,settings,messages:[{role:'user',id:'u'+id,text:'Stored '+id},
      {role:'assistant',id:'r'+id,status:'completed',text:'Answer '+id}]});
    localStorage.setItem('lazyrig.draft.'+id,JSON.stringify({draft:'Draft '+id}));
    localStorage.setItem('lazyrig.mcp-auto.'+id+'.'+'b'.repeat(32),'1');
  }
  for(let i=0;i<count;i++){
    const id='f'+pad(i);
    folders.push({id,name:'Group '+pad(i),collapsed:i%2===1});
    for(const child of ['a','b'])add(id+child,id,'Member '+pad(i)+child);
  }
  for(let i=0;i<unfiled;i++)add('c'+pad(i),null,(i%2?'Pine ':'Oak ')+pad(i));
  await put('lazyrig-chat',{threads});
  await put('lazyrig-chat-folders',{folders,memberships:threads.map(t=>({id:t.id,folderId:t.folderId})),
    metadata:[{id:'legacy-import',complete:true}]});
  localStorage.setItem('lazyrig.chat',current);
  localStorage.setItem('lazyrig.history-order.v1',JSON.stringify({
    threadIds:threads.map(t=>t.id),folderIds:folders.map(f=>f.id)}));
}"""

READ = """async store => new Promise((resolve,reject)=>{
  const open=indexedDB.open(store==='threads'?'lazyrig-chat':'lazyrig-chat-folders');
  open.onsuccess=()=>{
    const db=open.result,tx=db.transaction(store),r=tx.objectStore(store).getAll();
    tx.oncomplete=()=>{db.close();resolve(Object.fromEntries(r.result.map(o=>[o.id,o])));};
    tx.onabort=()=>reject(tx.error);
  };open.onerror=()=>reject(open.error);
})"""


def records(page, store='threads'):
    return page.evaluate(READ, store)


def pick(page, key):
    return page.locator(f'#chat-threads :is([data-thread="{key}"],[data-folder-toggle="{key}"])[aria-pressed]')


def chosen(page):
    return page.locator('#chat-threads button[aria-pressed="true"]').evaluate_all(
        'a=>a.map(el=>el.dataset.thread || el.dataset.folderToggle)')


def begin(page, key, *, folder=False, touch=False):
    menu = 'folder' if folder else 'thread'
    option = 'folders' if folder else 'conversations'
    for target in [f'[data-{menu}-menu="{key}"]', '#chat-select-' + option]:
        control = page.locator(target)
        control.tap() if touch else control.click()
    expect(page.locator('#chat-selection-bar')).to_be_visible()
    expect(page.locator('#chat-threads input, #chat-threads [role=checkbox]')).to_have_count(0)
    expect(pick(page, key)).to_have_attribute('aria-pressed', 'true')


def show_chat(page):
    expect(page.locator('#connection')).to_have_text('Server online')
    page.locator('nav [data-view="chat"]').click()
    if not page.locator('#chat-history').is_visible():
        page.locator('#chat-history-toggle').click()
    expect(page.locator('#chat-send')).to_be_enabled()


def far_end(page, first, last):
    history = page.locator('#chat-threads')
    history.evaluate('el=>el.scrollTop=el.scrollHeight')
    top = history.evaluate('el=>el.scrollTop')
    assert top > 1000
    expect(pick(page, first)).not_to_be_in_viewport()
    expect(pick(page, last)).to_be_in_viewport()
    pick(page, last).click(modifiers=['Shift'])
    assert history.evaluate('el=>el.scrollTop') == top
    return top


def row_style(page, key):
    """Capture actual visible row geometry, text, icon, menu, folder count and caret."""
    page.mouse.move(1, 1)
    page.evaluate("document.activeElement.blur()")
    page.wait_for_timeout(200)
    return page.locator(f'[data-thread="{key}"],[data-folder-toggle="{key}"]').evaluate("""el=>{
      const row=el.parentElement;
      function style(n, pseudo=null){
        const c=getComputedStyle(n,pseudo),r=n.getBoundingClientRect();
        return [r.x,r.y,r.width,r.height,c.display,c.backgroundColor,c.color,c.font,c.lineHeight,
          c.padding,c.margin,c.gap,c.border,c.borderRadius,c.boxShadow,c.overflow,c.whiteSpace,
          c.textOverflow,c.transform,c.opacity,c.visibility,c.stroke,c.fill,c.width,c.height];
      }
      return [style(row),...[...row.querySelectorAll('*')].map(n=>style(n)),style(el,'::after')];
    }""")


def ask(page, title):
    page.locator('#chat-picked-delete').click()
    expect(page.locator('#chat-folder-title')).to_have_text(title)
    expect(page.locator('#chat-folder-dialog .actions .close-dialog')).to_be_focused()


def confirm(page):
    page.locator('#chat-folder-remove').click()
    expect(page.locator('#chat-folder-dialog')).not_to_be_visible()
    expect(page.locator('#chat-selection-bar')).not_to_be_visible()


def exercise_drags(page, passed):
    def row(key):
        return page.locator(f'#chat-threads :is([data-thread="{key}"],[data-folder-toggle="{key}"])')

    def layout():
        return page.locator('#chat-threads').evaluate("""el=>{
          const ids=group=>[...group.querySelectorAll('[data-thread]')].map(b=>b.dataset.thread);
          return [...el.querySelectorAll('[data-folder-drop]')].map(g=>[g.dataset.folderDrop,ids(g)]);
        }""")

    def drag(source, destination, edge=None):
        target = row(destination)
        point = None if not edge else {'x': 24, 'y': 3 if edge == 'before' else target.bounding_box()['height'] - 3}
        row(source).drag_to(target, target_position=point)
        expect(page.locator('#chat-threads .is-dragging,#chat-threads .is-drop-target,'
                            '#chat-threads .is-drop-before,#chat-threads .is-drop-after')).to_have_count(0)

    def moved():
        expect(page.locator('#chat-selection-bar')).to_be_hidden()

    def reload_and_check():
        saved = layout()
        page.reload()
        show_chat(page)
        assert layout() == saved
        ordered = page.evaluate("JSON.parse(localStorage.getItem('lazyrig.history-order.v1'))")
        keys = [key for folder, children in saved for key in children]
        assert len(keys) == len(set(keys)) == 14
        assert sorted(ordered['threadIds']) == sorted(keys)
        assert ordered['folderIds'] == [group for group, _ in saved if group]
        memberships = records(page, 'memberships')
        threads = records(page)
        for folder, children in saved:
            for key in children:
                assert threads[key]['folderId'] == memberships[key]['folderId'] == (folder or None)
                assert threads[key]['messages'] == original[key]['messages']
                assert threads[key]['updated'] == original[key]['updated']

    original = records(page)
    row('c03').click()
    row('c01').click(modifiers=['Shift'])
    prior = layout()
    assert chosen(page) == ['c01', 'c02', 'c03']
    drag('c02', 'c01', 'before')
    drag('c00', 'c04', 'after')
    row('c02').drag_to(page.locator('#chat-composer'))
    assert layout() == prior and chosen(page) == ['c01', 'c02', 'c03']
    drag('c02', 'c05', 'after')
    moved()
    assert layout()[-1][1] == ['c00', 'c04', 'c05', 'c01', 'c02', 'c03']
    reload_and_check()
    passed('A reverse Shift range moves as a block from its middle row. Self, unselected and outside drags do nothing.')

    begin(page, 'f02', folder=True)
    pick(page, 'f01').click()
    prior = layout()
    drag('f02', 'f01', 'before')
    # Child buttons are inert in folder mode. Drop at the actual child's
    # screen coordinates so the browser chooses the hit target.
    start, end = row('f01').bounding_box(), row('f00b').bounding_box()
    page.mouse.move(start['x'] + 24, start['y'] + 12)
    page.mouse.down()
    page.mouse.move(end['x'] + 24, end['y'] + 12, steps=10)
    page.mouse.move(end['x'] + 24, end['y'] + 13)
    page.mouse.up()
    assert layout() == prior and chosen(page) == ['f01', 'f02']
    drag('f02', 'f00', 'before')
    moved()
    assert layout() == [prior[1], prior[2], prior[0], prior[3], prior[4]]
    assert records(page, 'folders')['f01']['collapsed']
    reload_and_check()
    passed('Selected folders keep their contents, order and collapsed state. Dropping on a child never nests folders.')

    row('c04').click()
    page.locator('#chat-prompt').fill('Unsaved text stays here')
    begin(page, 'c04')
    pick(page, 'f00b').click()
    pick(page, 'f02a').click()
    assert chosen(page) == ['f02a', 'f00b', 'c04']
    drag('f00b', 'f03')
    moved()
    expect(row('f03')).to_have_attribute('aria-expanded', 'true')
    assert dict(layout())['f03'] == ['f03a', 'f03b', 'f02a', 'f00b', 'c04']
    expect(row('c04')).to_have_attribute('aria-current', 'true')
    expect(row('f03')).to_have_attribute('aria-current', 'location')
    expect(page.locator('#chat-prompt')).to_have_value('Unsaved text stays here')
    reload_and_check()
    expect(page.locator('#chat-prompt')).to_have_value('Unsaved text stays here')
    passed('Conversations from different groups enter a collapsed folder in sidebar order. Active chat and draft survive reload.')

    begin(page, 'c04')
    pick(page, 'f03a').click()
    pick(page, 'c05').click()
    drag('c05', 'c00', 'before')
    moved()
    assert dict(layout())[''] == ['f03a', 'c04', 'c05', 'c00', 'c01', 'c02', 'c03']
    assert dict(layout())['f03'] == ['f03b', 'f02a', 'f00b']
    reload_and_check()
    passed('A mixed selection returns to Unfiled at the drop edge with no duplicate or missing entries.')

    page.locator('#chat-history-search').fill('Oak')
    begin(page, 'c00')
    pick(page, 'c02').click()
    prior = layout()
    drag('c00', 'c04', 'before')
    assert layout() == prior and chosen(page) == ['c00', 'c02']
    page.locator('#chat-history-search').fill('')
    pick(page, 'c00').click()
    pick(page, 'c01').click()
    before = records(page, 'memberships')
    page.evaluate("""() => {
      const put=IDBObjectStore.prototype.put;
      IDBObjectStore.prototype.put=function(value,...rest){
        if(this.name==='memberships' && value.id==='c01'){this.transaction.abort();return;}
        return put.call(this,value,...rest);
      };
    }""")
    drag('c00', 'f01')
    expect(page.locator('#toast')).to_contain_text('Could not move conversations')
    assert records(page, 'memberships') == before and layout() == prior
    assert records(page, 'folders')['f01']['collapsed']
    reload_and_check()
    passed('Search blocks reordering. An aborted group move preserves all members, collapsed state and ranks.')

    # A second tab moved a member after we selected the group.
    begin(page, 'c00')
    pick(page, 'c01').click()
    peer = page.context.new_page()
    peer.goto(page.url)
    show_chat(peer)
    peer.locator('[data-thread="c01"]').drag_to(peer.locator('[data-folder-toggle="f00"]'))
    expect(peer.locator('[data-folder="f00"] [data-thread="c01"]')).to_be_visible()
    peer.close()
    drag('c00', 'f01')
    expect(page.locator('#toast')).to_contain_text('History changed')
    saved = records(page, 'memberships')
    assert saved['c00']['folderId'] is None and saved['c01']['folderId'] == 'f00'
    assert records(page, 'folders')['f01']['collapsed']
    page.reload()
    show_chat(page)
    assert 'c01' in dict(layout())['f00'] and 'c00' in dict(layout())['']
    passed('A real move in a second tab invalidates the whole stale selection without overwriting the other tab.')


def main():
    output = Path(os.environ.get('HISTORY_BATCH_QA_OUTPUT', 'test-results/history-batch'))
    output.mkdir(parents=True, exist_ok=True)
    errors, changes, checks = [], [], []
    with tempfile.TemporaryDirectory() as root, sync_playwright() as pw:
        config = copy.deepcopy(DEFAULT)
        config.update(data_dir=root, terminal_metrics=False)
        service = Service(config)
        server = ThreadingHTTPServer(('127.0.0.1', 0), handler(service))
        threading.Thread(target=server.serve_forever, daemon=True).start()
        origin = f'http://127.0.0.1:{server.server_port}'
        browser = pw.chromium.launch(headless=True, executable_path=os.environ.get('CHROMIUM_EXECUTABLE'))

        def observe(tab):
            tab.set_default_timeout(6000)
            tab.on('pageerror', lambda e: errors.append(str(e)))
            tab.on('request', lambda r: changes.append((r.method, r.url.split(origin)[-1]))
                   if r.method not in ('GET', 'HEAD', 'OPTIONS') else None)
            return tab

        def seed(count=3, unfiled=6, current='c05', mobile=False):
            viewport = {'width': 390, 'height': 844} if mobile else {'width': 1600, 'height': 920}
            tab = observe(browser.new_context(viewport=viewport, has_touch=mobile, is_mobile=mobile).new_page())
            tab.goto(origin + '/favicon.svg')
            tab.evaluate(SEED, [count, unfiled, current])
            tab.goto(origin)
            show_chat(tab)
            return tab

        def snap(name):
            page.wait_for_timeout(240)  # Let the dialog opening and touch highlight settle.
            page.screenshot(path=str(output / (name + '.png')), animations='disabled')

        def passed(text):
            print(text, flush=True)
            checks.append(text)

        try:
            page = seed(count=4, current='c04')
            exercise_drags(page, passed)
            page.context.close()

            page = seed(current='f00a')
            original = row_style(page, 'f00a')
            folder = row_style(page, 'f00')
            button = page.locator('[data-thread="f00a"]').element_handle()
            begin(page, 'f00a')
            pick(page, 'c04').press('Shift+Enter')
            assert len(chosen(page)) == 9
            assert button.evaluate('b=>b.isConnected')
            assert row_style(page, 'f00a') == original
            expect(page.locator('#chat-threads [aria-current="location"]')).to_have_count(0)
            page.locator('#chat-selection-exit').click()
            heading = page.locator('[data-folder-toggle="f00"]').element_handle()
            begin(page, 'f00', folder=True)
            pick(page, 'f02').press('Shift+Space')
            assert chosen(page) == ['f00', 'f01', 'f02']
            assert heading.evaluate('b=>b.isConnected')
            assert row_style(page, 'f00') == folder
            expect(page.locator('#chat-threads .thread-row.active')).to_have_count(0)
            expect(page.locator('[data-folder-toggle="f00"] small')).to_have_text('2')
            expect(page.locator('[data-folder-toggle="f00"]')).to_have_attribute('aria-expanded', 'true')
            pick(page, 'f01').press('Enter')
            assert chosen(page) == ['f00', 'f02']
            page.keyboard.press('Escape')
            expect(page.locator('[data-folder-toggle="f01"]')).to_be_focused()
            expect(page.locator('#chat-threads [aria-pressed]')).to_have_count(0)
            expect(page.locator('[data-thread="f00a"]')).to_have_attribute('aria-current', 'true')
            expect(page.locator('[data-folder-toggle="f00"]')).to_have_attribute('aria-current', 'location')
            assert row_style(page, 'f00a') == original and row_style(page, 'f00') == folder
            page.context.close()
            passed('Existing buttons, full row styles, keyboard selection, focus return and folder contents match normal browsing.')

            page = seed()
            page.locator('[data-thread="c00"]').press('Enter')
            page.locator('[data-thread="c04"]').press('Shift+Space')
            assert chosen(page) == ['c00', 'c01', 'c02', 'c03', 'c04']
            expect(pick(page, 'c04')).to_be_focused()
            page.locator('[data-thread-menu="c03"]').click()
            expect(page.locator('#chat-selection-bar')).not_to_be_visible()
            expect(page.locator('#chat-thread-menu')).to_be_visible()
            page.keyboard.press('Escape')
            expect(page.locator('[data-thread-menu="c03"]')).to_be_focused()
            page.locator('[data-folder-toggle="f00"]').press('Space')
            expect(page.locator('[data-folder-toggle="f00"]')).to_have_attribute('aria-expanded', 'false')
            page.locator('[data-folder-toggle="f02"]').press('Shift+Enter')
            assert chosen(page) == ['f00', 'f01', 'f02']
            page.locator('[data-folder-menu="f01"]').click()
            expect(page.locator('#chat-selection-bar')).not_to_be_visible()
            expect(page.locator('#chat-folder-title')).to_have_text('Manage folder')
            page.keyboard.press('Escape')
            assert len(records(page)) == 12 and len(records(page, 'folders')) == 3
            page.context.close()
            passed('Keyboard-only range entry and both existing row action menus work without carrying over a batch.')

            page = seed(unfiled=90, current='f00a')
            before = records(page)
            snap('normal')
            begin(page, 'f00a')
            snap('conversation-start')
            position = far_end(page, 'f00a', 'c89')
            expected = ['f00a', 'f00b', 'f02a', 'f02b'] + [f'c{i:02}' for i in range(90)]
            assert chosen(page) == expected
            expect(page.locator('#chat-picked-count')).to_have_text('94 selected')
            snap('conversation-scrolled')
            ask(page, 'Delete 94 conversations?')
            expect(page.locator('.folder-removal-switch')).not_to_be_visible()
            snap('conversation-confirm')
            page.locator('#chat-folder-dialog .actions .close-dialog').click()
            assert records(page) == before and chosen(page) == expected
            assert page.locator('#chat-threads').evaluate('e=>e.scrollTop') == position
            ask(page, 'Delete 94 conversations?')
            confirm(page)
            survivors = {'f01a', 'f01b'}
            assert set(records(page)) == survivors == set(records(page, 'memberships'))
            assert set(records(page, 'folders')) == {'f00', 'f01', 'f02'}
            assert page.evaluate("""() => {
              const order=JSON.parse(localStorage.getItem('lazyrig.history-order.v1'));
              return order.threadIds.join()==='f01a,f01b'&&order.folderIds.join()==='f00,f01,f02'&&
                !localStorage.getItem('lazyrig.draft.c89') && !!localStorage.getItem('lazyrig.draft.f01b') &&
                Object.keys(localStorage).filter(k=>k.startsWith('lazyrig.mcp-auto.')).every(k=>k.startsWith('lazyrig.mcp-auto.f01')) &&
                Object.keys(localStorage).filter(k=>k.startsWith('lazyrig.mcp-auto.')).length===2;
            }""")
            page.reload()
            show_chat(page)
            assert set(records(page)) == survivors
            assert records(page)['f01b']['messages'] == before['f01b']['messages']
            page.context.close()
            passed(f'94 selected across {position}px scroll. Cancel, delete, collapsed exclusions, drafts, grants, memberships, order and reload passed.')

            page = seed()
            page.locator('[data-thread="f00a"]').click()
            page.locator('[data-thread="f02b"]').click(modifiers=['Shift'])
            assert chosen(page) == ['f00a', 'f00b', 'f02a', 'f02b']
            page.locator('[data-folder-toggle="f00"]').click()
            expect(page.locator('#chat-picked-count')).to_have_text('0 selected')
            expect(page.locator('[data-folder-toggle="f00"]')).to_have_attribute('aria-expanded', 'false')
            pick(page, 'c00').click()
            pick(page, 'c04').press('Space')
            assert chosen(page) == ['c00', 'c04']
            page.locator('#chat-history-search').fill('Oak')
            assert chosen(page) == []
            expect(page.locator('#chat-picked-delete')).to_be_disabled()
            pick(page, 'c04').press('Enter')
            pick(page, 'c00').press('Shift+Space')
            assert chosen(page) == ['c00', 'c02', 'c04']
            ask(page, 'Delete 3 conversations?')
            page.keyboard.press('Escape')
            expect(page.locator('#chat-folder-dialog')).not_to_be_visible()
            assert chosen(page) == ['c00', 'c02', 'c04']
            page.keyboard.press('Escape')
            expect(page.locator('#chat-selection-bar')).not_to_be_visible()
            expect(page.locator('#chat-history')).to_be_visible()
            begin(page, 'c00')
            pick(page, 'c04').click(modifiers=['Shift'])
            ask(page, 'Delete 3 conversations?')
            confirm(page)
            page.locator('#chat-history-search').fill('')
            assert {k for k in records(page) if k.startswith('c')} == {'c01', 'c03', 'c05'}
            page.context.close()
            passed('Direct Shift-click, nonadjacent selection, keyboard and reverse range passed. Folding or searching clears picks and filtered chats survive.')

            page = seed(count=0, unfiled=100, current='c99')
            # The usual shortcut requires no menu. Scroll using a real wheel event
            # after a normal click, then Shift-click with the first chat off screen.
            page.locator('[data-thread="c00"]').click()
            page.locator('#chat-threads').hover()
            page.mouse.wheel(0, 6000)
            end = page.locator('[data-thread="c99"]')
            expect(end).to_be_in_viewport()
            expect(page.locator('[data-thread="c00"]')).not_to_be_in_viewport()
            top = page.locator('#chat-threads').evaluate('e=>e.scrollTop')
            end.click(modifiers=['Shift'])
            assert chosen(page) == [f'c{i:02}' for i in range(100)]
            assert page.locator('#chat-threads').evaluate('e=>e.scrollTop') == top
            ask(page, 'Delete 100 conversations?')
            confirm(page)
            expect(page.locator('[data-thread]')).to_have_count(1)
            assert len(records(page)) == 1 and not next(iter(records(page).values()))['messages']
            page.context.close()
            passed(f'Normal click, wheel scroll {top}px, Shift-click the last row and confirm deleted all 100 chats.')

            page = seed(count=40, unfiled=0, current='f00a')
            page.locator('[data-folder-toggle="f00"]').click()
            expect(page.locator('[data-folder-toggle="f00"]')).to_have_attribute('aria-expanded', 'false')
            page.locator('#chat-threads').hover()
            page.mouse.wheel(0, 6000)
            end = page.locator('[data-folder-toggle="f39"]')
            expect(end).to_be_in_viewport()
            expect(page.locator('[data-folder-toggle="f00"]')).not_to_be_in_viewport()
            top = page.locator('#chat-threads').evaluate('e=>e.scrollTop')
            end.click(modifiers=['Shift'])
            assert chosen(page) == [f'f{i:02}' for i in range(40)]
            assert page.locator('#chat-threads').evaluate('e=>e.scrollTop') == top
            ask(page, 'Remove 40 folders?')
            expect(page.locator('#chat-folder-summary')).to_contain_text('80 conversations')
            confirm(page)
            assert len(records(page)) == 80 and not records(page, 'folders')
            assert all(thread['folderId'] is None for thread in records(page).values())
            page.context.close()
            passed(f'Normal folder click, wheel scroll {top}px and Shift-click selected 40 folders with 80 interleaved chats. The default kept every chat.')

            for erase in [False, True]:
                page = seed(count=40, unfiled=2, current='f01b')
                before = records(page)
                begin(page, 'f01', folder=True)
                expect(page.locator('#chat-threads [aria-pressed]')).to_have_count(40)
                top = far_end(page, 'f01', 'f38')
                selected = {f'f{i:02}' for i in range(1, 39)}
                assert chosen(page) == sorted(selected)
                members = {k for k, t in before.items() if t['folderId'] in selected}
                assert len(members) == 76
                snap('folders-scrolled')
                ask(page, 'Remove 38 folders?')
                expect(page.locator('#chat-folder-summary')).to_contain_text('76 conversations')
                switch = page.locator('#chat-folder-delete-conversations')
                expect(switch).not_to_be_checked()
                expect(page.locator('#chat-folder-removal-note')).to_contain_text('76 conversations will be kept')
                switch.check()
                expect(page.locator('#chat-folder-removal-note')).to_contain_text('76 conversations will be deleted')
                page.locator('#chat-folder-dialog .actions .close-dialog').click()
                assert records(page) == before
                assert len(records(page, 'folders')) == 40 and chosen(page) == sorted(selected)
                assert page.locator('#chat-threads').evaluate('e=>e.scrollTop') == top
                ask(page, 'Remove 38 folders?')
                expect(switch).not_to_be_checked()
                if erase:
                    switch.check()
                snap('folders-delete' if erase else 'folders-keep')
                confirm(page)
                page.reload()
                show_chat(page)
                saved, links = records(page), records(page, 'memberships')
                assert set(records(page, 'folders')) == {'f00', 'f39'}
                assert set(saved) == set(links) == set(before) - (members if erase else set())
                for key, thread in saved.items():
                    assert thread['messages'] == before[key]['messages']
                    expected = None if key in members else before[key]['folderId']
                    assert links[key]['folderId'] == thread['folderId'] == expected
                    assert page.evaluate("id=>!!localStorage.getItem('lazyrig.mcp-auto.'+id+'.'+'b'.repeat(32))", key)
                if not erase:
                    expect(page.locator('#chat-prompt')).to_have_value('Draft f01b')
                page.context.close()
                action = 'deleted' if erase else 'kept'
                passed(f'38 folders across {top}px scroll. Only folders were selected. Cancel then {action} 76 chats including 38 collapsed members. Reload passed.')

            page = seed()
            page.locator('[data-folder-toggle="f00"]').click()
            expect(page.locator('[data-folder-toggle="f00"]')).to_have_attribute('aria-expanded', 'false')
            page.locator('[data-folder-toggle="f02"]').click(modifiers=['Shift'])
            assert chosen(page) == ['f00', 'f01', 'f02']
            page.locator('#chat-history-search').fill('Member 01a')
            expect(page.locator('#chat-picked-count')).to_have_text('0 selected')
            pick(page, 'f01').press('Space')
            ask(page, 'Remove 1 folder?')
            expect(page.locator('#chat-folder-summary')).to_contain_text('2 conversations')
            page.locator('#chat-folder-delete-conversations').check()
            confirm(page)
            assert set(records(page, 'folders')) == {'f00', 'f02'}
            assert set(records(page)).isdisjoint(['f01a', 'f01b'])
            page.context.close()
            passed('Direct folder Shift-click and filtered folder counts include every hidden child only on explicit content deletion.')

            page = seed(mobile=True)
            begin(page, 'f00a', touch=True)
            pick(page, 'f02b').tap()
            assert chosen(page) == ['f00a', 'f02b']
            snap('mobile-conversations')
            page.locator('#chat-picked-delete').tap()
            expect(page.locator('#chat-folder-title')).to_have_text('Delete 2 conversations?')
            page.locator('#chat-folder-dialog .actions .close-dialog').tap()
            page.locator('#chat-selection-exit').tap()
            expect(page.locator('#chat-selection-bar')).not_to_be_visible()
            begin(page, 'f00', folder=True, touch=True)
            pick(page, 'f02').tap()
            assert chosen(page) == ['f00', 'f02']
            snap('mobile-folders')
            page.locator('#chat-picked-delete').tap()
            expect(page.locator('#chat-folder-summary')).to_contain_text('4 conversations')
            expect(page.locator('#chat-folder-delete-conversations')).not_to_be_checked()
            assert page.locator('#chat-folder-dialog').evaluate('e=>e.scrollWidth<=e.clientWidth')
            snap('mobile-confirm')
            page.locator('#chat-folder-remove').tap()
            expect(page.locator('#chat-folder-dialog')).not_to_be_visible()
            assert set(records(page, 'folders')) == {'f01'}
            assert len(records(page)) == 12
            begin(page, 'f01', folder=True, touch=True)
            pick(page, 'f01').press('Space')
            expect(page.locator('#chat-picked-delete')).to_be_disabled()
            page.locator('#chat-selection-exit').tap()
            begin(page, 'f00a', touch=True)
            pick(page, 'f02b').tap()
            page.locator('#chat-picked-delete').tap()
            page.locator('#chat-folder-remove').tap()
            expect(page.locator('#chat-folder-dialog')).not_to_be_visible()
            assert set(records(page)).isdisjoint(['f00a', 'f02b']) and len(records(page)) == 10
            page.context.close()
            passed('Phone drawer touch selection, cancellation, nonadjacent folders, move to Unfiled and two-chat deletion passed.')

            # A second page can be holding a draft save or reach pagehide after deletion.
            for notify in [True, False]:
                page = seed()
                peer = observe(page.context.new_page())
                if not notify:
                    peer.add_init_script("Object.defineProperty(window,'BroadcastChannel',{value:undefined});")
                peer.goto(origin)
                show_chat(peer)
                peer.locator('#chat-prompt').fill('Stale tab draft')
                begin(page, 'c05')
                pick(page, 'c03').click()
                ask(page, 'Delete 2 conversations?')
                confirm(page)
                if notify:
                    expect(peer.locator('[data-thread="c05"]')).to_have_count(0)
                    expect(peer.locator('#chat-prompt')).not_to_have_value('Stale tab draft')
                else:
                    # No notification, so explicitly exercise the conditional save.
                    peer.locator('#chat-prompt').fill('Missed the deletion')
                peer.wait_for_timeout(600)
                peer.goto(origin + '/favicon.svg')
                peer.close()
                page.reload()
                show_chat(page)
                assert set(records(page)).isdisjoint({'c03', 'c05'})
                assert set(records(page, 'memberships')).isdisjoint({'c03', 'c05'})
                assert not page.evaluate("localStorage.getItem('lazyrig.draft.c05')")
                page.context.close()
            passed('A second tab cannot recreate deleted chats from a delayed save or pagehide even if it misses peer notification.')

            page = seed(count=0, unfiled=3, current='c01')
            peer = observe(page.context.new_page())
            peer.goto(origin)
            show_chat(peer)
            begin(page, 'c00')
            pick(page, 'c02').click(modifiers=['Shift'])
            ask(page, 'Delete 3 conversations?')
            confirm(page)
            expect(peer.locator('[data-thread]')).to_have_count(1)
            assert len(records(page)) == 1
            new = next(iter(records(page).values()))
            assert not new['messages'] and not new.get('folderId') and not new.get('draft')
            expect(peer.locator('#chat-prompt')).to_have_value('')
            peer.close()
            page.reload()
            show_chat(page)
            assert set(records(page)) == {new['id']}
            page.context.close()
            passed('Deleting every chat leaves exactly one clean, usable new conversation across two open tabs and reload.')

            # Make an in-flight external update after the destructive count was shown.
            page = seed()
            before = records(page)
            begin(page, 'f00', folder=True)
            pick(page, 'f02').click()
            ask(page, 'Remove 2 folders?')
            page.locator('#chat-folder-delete-conversations').check()
            page.evaluate("""() => new Promise(resolve=>{
              const open=indexedDB.open('lazyrig-chat-folders');
              open.onsuccess=()=>{const db=open.result,tx=db.transaction('memberships','readwrite');
                tx.objectStore('memberships').put({id:'c01',folderId:'f00'});
                tx.oncomplete=()=>{db.close();resolve();};};
            })""")
            page.locator('#chat-folder-remove').click()
            expect(page.locator('#toast')).to_contain_text('History changed')
            assert len(records(page, 'folders')) == 3 and records(page) == before
            page.context.close()
            passed('Changing folder membership during confirmation aborts deletion. New uncounted members survive.')

            page = seed()
            before = records(page)
            begin(page, 'c00')
            pick(page, 'c02').click()
            ask(page, 'Delete 2 conversations?')
            page.evaluate("""() => {
              const remove=IDBObjectStore.prototype.delete;
              IDBObjectStore.prototype.delete=function(key){
                if(this.name==='threads' && key==='c02'){this.transaction.abort();return;}
                return remove.call(this,key);
              };
            }""")
            page.locator('#chat-folder-remove').click()
            expect(page.locator('#toast')).to_contain_text('Could not delete conversations')
            assert records(page) == before
            assert set(records(page, 'memberships')) == set(before)
            assert page.evaluate("!!localStorage.getItem('lazyrig.draft.c00')")
            page.context.close()
            passed('Injected mid-batch IndexedDB abort leaves both selected chats, their drafts and memberships intact.')

            page = seed(current='f00a')
            peer = observe(page.context.new_page())
            peer.goto(origin)
            show_chat(peer)
            page.evaluate("""() => {
              const original=window.api;
              window.api=(path,...args)=>path==='/api/server/chat-tool-limits'
                ?new Promise((resolve,reject)=>{window.cancelPrep=()=>reject(new Error('Fixture ended'));})
                :original(path,...args);
            }""")
            page.locator('#chat-prompt').fill('Preparing')
            page.locator('#chat-send').click()
            page.wait_for_function("!!window.cancelPrep")
            begin(page, 'f00b')
            expect(pick(page, 'f00a')).to_be_disabled()
            page.locator('#chat-selection-exit').click()
            for test_page in (page, peer):
                begin(test_page, 'f00', folder=True)
                pick(test_page, 'f01').press('Space')
                ask(test_page, 'Remove 2 folders?')
                test_page.locator('#chat-folder-delete-conversations').check()
                test_page.locator('#chat-folder-remove').click()
                expect(test_page.locator('#toast')).to_contain_text('Stop or finish active conversations')
                expect(test_page.locator('#chat-folder-dialog')).to_be_visible()
                assert len(records(page)) == 12
                test_page.keyboard.press('Escape')
            page.evaluate("window.cancelPrep()")
            expect(page.locator('#chat-send')).to_be_enabled()
            page.context.close()
            passed('A preparation held before HTTP submission blocks deleting its chats in the original and a second tab.')

            page = seed(current='c05')
            begin(page, 'f00', folder=True)
            pick(page, 'f01').press('Space')
            ask(page, 'Remove 2 folders?')
            page.locator('#chat-folder-delete-conversations').check()
            page.evaluate("""() => new Promise(resolve=>{
              const open=indexedDB.open('lazyrig-chat');
              open.onsuccess=()=>{const db=open.result,tx=db.transaction('threads','readwrite');
                const s=tx.objectStore('threads'),read=s.get('f01b');
                read.onsuccess=()=>{const t=read.result;t.draft='Newer remote draft';
                  t.messages.push({role:'assistant',id:'busy',status:'running',jobId:'example'});s.put(t);};
                tx.oncomplete=()=>{db.close();resolve();};};
            })""")
            page.locator('#chat-folder-remove').click()
            expect(page.locator('#toast')).to_contain_text('Stop or finish active conversations')
            assert len(records(page)) == 12 and len(records(page, 'folders')) == 3
            page.locator('#chat-folder-delete-conversations').uncheck()
            confirm(page)
            latest = records(page)['f01b']
            assert latest['folderId'] is None and latest['draft'] == 'Newer remote draft'
            assert latest['messages'][-1]['jobId'] == 'example' and latest['messages'][-1]['status'] == 'running'
            page.context.close()
            passed('An unseen running job in a collapsed folder blocks the whole destructive transaction. Keeping conversations preserves its latest receipt and draft.')

            assert not errors, errors
            assert not changes, changes
            (output / 'history-batch.json').write_text(json.dumps({
                'checks': checks, 'page_errors': errors, 'mutating_requests': changes,
                'browser': browser.version,
            }, indent=2), encoding='utf-8')
        except Exception:
            if not page.is_closed():
                snap('failure')
            raise
        finally:
            browser.close()
            server.shutdown()
            server.server_close()
            service.close()


if __name__ == '__main__':
    main()
