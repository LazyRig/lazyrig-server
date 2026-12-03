"""Protect saved conversations while the MCP catalog is being prepared.

Real Chromium/HTTP/IndexedDB, with only catalog completion held by the test.
CHROMIUM_EXECUTABLE may select a local browser. No external tool is executed.
"""
import copy
import os
from pathlib import Path
import sys
import tempfile
import threading
from http.server import ThreadingHTTPServer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from playwright.sync_api import expect, sync_playwright
from lazyrig.server import handler
from support import DEFAULT, Service, fixture_png


def main():
    with tempfile.TemporaryDirectory() as directory:
        config = copy.deepcopy(DEFAULT)
        config.update(data_dir=directory, terminal_metrics=False)
        config["models"][0]["pipeline"] = "vlm"
        service = Service(config)
        server = ThreadingHTTPServer(('127.0.0.1', 0), handler(service))
        threading.Thread(target=server.serve_forever, daemon=True).start()
        origin = 'http://127.0.0.1:' + str(server.server_port)
        try:
            with sync_playwright() as playwright:
                launch = {'headless': True}
                if os.environ.get('CHROMIUM_EXECUTABLE'):
                    launch['executable_path'] = os.environ['CHROMIUM_EXECUTABLE']
                browser = playwright.chromium.launch(**launch)
                try:
                    page = browser.new_page(viewport={'width': 1600, 'height': 1000})
                    errors, inference_requests, confirmations = [], [], []
                    page.on('pageerror', lambda error: errors.append(str(error)))
                    page.on('request', lambda request: inference_requests.append(request.url)
                            if request.url.endswith('/v1/chat/completions') else None)
                    page.on('dialog', lambda dialog: (confirmations.append(dialog.message), dialog.dismiss()))
                    page.goto(origin + '/favicon.svg')
                    page.evaluate('''async () => {
                      const put=(name, stores, rows)=>new Promise((resolve,reject)=>{
                        const open=indexedDB.open(name);
                        open.onupgradeneeded=()=>{for(const s of stores)open.result.createObjectStore(s,{keyPath:'id'});};
                        open.onerror=()=>reject(open.error);
                        open.onsuccess=()=>{const db=open.result,tx=db.transaction(stores,'readwrite');
                          for(const [store,values] of Object.entries(rows))for(const value of values)tx.objectStore(store).put(value);
                          tx.oncomplete=()=>{db.close();resolve();};tx.onerror=()=>reject(tx.error);};
                      });
                      await put('lazyrig-chat',['threads'],{threads:[{
                        id:'preparing',folderId:'folder',title:'Protected tools',created:1000,updated:1000,
                        task:'chat',model:'qwen-chat',settings:{},draft:'',messages:[]
                      }]});
                      await put('lazyrig-chat-folders',['folders','memberships','metadata'],{
                        folders:[{id:'folder',name:'Project',collapsed:false}],
                        memberships:[{id:'preparing',folderId:'folder'}],metadata:[{id:'legacy-import',complete:true}]
                      });
                      localStorage.setItem('lazyrig.chat','preparing');
                    }''')
                    page.goto(origin)
                    expect(page.locator('#connection')).to_have_text('Server online')
                    page.locator('nav [data-view="chat"]').click()
                    expect(page.locator('#chat-send')).to_be_enabled()
                    page.evaluate('''async () => {
                      await Chat.setMCPServers(['a'.repeat(32)]);
                      MCP.catalog=()=>{window.catalogStarted=true;return new Promise((resolve,reject)=>{
                        window.rejectCatalog=()=>reject(new Error('Catalog cancelled by test'));
                      });};
                    }''')
                    page.locator('#chat-prompt').fill('Use the selected tools')
                    page.locator('#chat-send').click()
                    page.wait_for_function('window.catalogStarted === true')
                    expect(page.locator('#chat-send')).to_be_disabled()
                    if not page.locator('#chat-history').is_visible():
                        page.locator('#chat-history-toggle').click()
                    page.locator('[data-folder-menu="folder"]').click()
                    page.locator('#chat-folder-remove-start').click()
                    page.locator('#chat-folder-remove').click()
                    expect(page.locator('#toast')).to_contain_text('Stop or finish active conversations')
                    expect(page.locator('#chat-folder-dialog')).to_be_visible()
                    expect(page.locator('[data-folder="folder"]')).to_have_count(1)
                    expect(page.locator('[data-thread="preparing"]')).to_have_count(1)
                    page.locator('#chat-folder-dialog .close-dialog').first.click()
                    page.locator('[data-thread-menu="preparing"]').click()
                    page.locator('#chat-delete').click()
                    expect(page.locator('#toast')).to_contain_text('Stop or finish the active job')
                    assert not confirmations, 'Preparation must be blocked before deletion confirmation'
                    assert not inference_requests, 'Catalog preparation must not submit inference'
                    page.evaluate('window.rejectCatalog()')
                    expect(page.locator('#chat-send')).to_be_enabled()
                    expect(page.locator('#chat-prompt')).to_have_value('Use the selected tools')
                    page.reload()
                    expect(page.locator('#connection')).to_have_text('Server online')
                    expect(page.locator('[data-folder="folder"]')).to_have_count(1)
                    expect(page.locator('[data-thread="preparing"]')).to_have_count(1)
                    assert not errors, errors
                    assert not inference_requests
                    # A second draft can be composed while the first turn waits for server policy.
                    await_policy = """async () => {
                      await Chat.setMCPServers([]);
                      const read = window.api;
                      window.api = async (path, ...args) => {
                        if (path === '/api/server/chat-tool-limits') {
                          await new Promise(resolve => { window.releasePolicy = resolve; });
                        }
                        return read(path, ...args);
                      };
                    }"""
                    page.evaluate(await_policy)
                    first, second = Path(directory) / 'first.png', Path(directory) / 'second.png'
                    fixture_png(first, 'first')
                    fixture_png(second, 'second')
                    page.locator('#chat-files').set_input_files(first)
                    expect(page.locator('#chat-attachments img')).to_have_count(1)
                    page.locator('#chat-prompt').fill('First request')
                    page.locator('#chat-send').click()
                    page.wait_for_function('typeof window.releasePolicy === "function"')
                    page.locator('#chat-prompt').fill('Draft for the next turn')
                    page.locator('#chat-files').set_input_files(second)
                    expect(page.locator('#chat-attachments img')).to_have_count(2)
                    page.evaluate('window.releasePolicy()')
                    expect(page.locator('#chat-messages article.user')).to_contain_text('First request')
                    expect(page.locator('#chat-prompt')).to_have_value('Draft for the next turn')
                    expect(page.locator('#chat-attachments img')).to_have_count(1)
                    expect(page.locator('#chat-attachments img')).to_have_attribute('alt', 'second.png')
                    expect(page.locator('#chat-messages article.user img')).to_have_count(1)
                    expect(page.locator('#chat-messages article.user img')).to_have_attribute('alt', 'first.png')
                    page.reload()
                    expect(page.locator('#chat-prompt')).to_have_value('Draft for the next turn')
                    assert not errors, errors
                    print('PASS: preparation protects deletion, preserves edits to the next draft, and submits the original turn once.')
                finally:
                    browser.close()
        finally:
            server.shutdown()
            server.server_close()
            service.close()


if __name__ == '__main__':
    main()
