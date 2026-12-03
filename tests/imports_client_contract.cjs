'use strict';

// Exercise request ordering in the actual Imports renderer. Geometry and scrolling
// are covered separately against a real browser in browser_import_logs.py.
const assert = require('node:assert/strict');
const {readFileSync} = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const {test} = require('node:test');

function client() {
  const requests = [];
  const globals = {
    view: 'downloads',
    done: status => ['completed', 'failed', 'cancelled', 'interrupted'].includes(status),
    document: {
      hidden: false,
      createDocumentFragment: () => ({nodes: [], append(node) { this.nodes.push(node); }}),
      createElement: () => ({})
    },
    api: url => new Promise((resolve, reject) => requests.push({url, resolve, reject})),
    toast: () => {}
  };
  const context = vm.createContext(globals);
  vm.runInContext(readFileSync(path.join(__dirname, '../lazyrig/web/imports.js'), 'utf8'), context);
  vm.runInContext('importStatusConnected = true', context);
  return {context, requests};
}

function logPanel(context) {
  const children = [];
  const log = {children, clientHeight: 100, scrollHeight: 100, scrollTop: 0,
    append(fragment) {
      for (const node of fragment.nodes) {
        children.push(node);
        node.remove = () => children.splice(children.indexOf(node), 1);
      }
    }};
  const feedback = {hidden: true};
  const details = {open: false, isConnected: true, dataset: {downloadLog: 'test-id'},
    querySelector: selector => selector === '.conversion-log' ? log : feedback};
  return {details, log, feedback, update: context.bindDownloadLog(details)};
}

const settle = () => new Promise(resolve => setImmediate(resolve));

test('closed logs cost no requests and stale responses cannot replace a reopened log', async () => {
  const {context, requests} = client();
  const {details, log, feedback, update} = logPanel(context);
  update(true);
  assert.equal(requests.length, 0);
  details.open = true;
  details.ontoggle();
  update(true);
  assert.equal(requests.length, 1);
  assert.equal(requests[0].url, '/api/downloads/test-id/log');
  details.open = false;
  details.ontoggle();
  details.open = true;
  details.ontoggle();
  requests[1].reject(new Error('connection lost'));
  await settle();
  assert.equal(feedback.hidden, false);
  update(true);
  requests[2].resolve({status: 'completed', log: ['final line']});
  await settle();
  requests[0].resolve({status: 'converting', log: ['out of date']});
  await settle();
  assert.equal(feedback.hidden, true);
  assert.deepEqual(log.children.map(node => node.textContent), ['final line\n']);
  update(true);
  assert.equal(requests.length, 3);
});

test('history keeps its cursor during a retry and discards replies from a previous view', async () => {
  const {context, requests} = client();
  context.state = {downloads: [{id: 'new', status: 'completed'}], download_history_cursor: 'head'};
  vm.runInContext('renderDownloads = () => {}', context);
  const first = context.loadOlderImports();
  await context.loadOlderImports();
  assert.equal(requests.length, 1);
  requests[0].reject(new Error('offline'));
  await first;
  const retry = context.loadOlderImports();
  assert.equal(requests[1].url, '/api/downloads/history?before=head');
  requests[1].resolve({downloads: [{id: 'older', status: 'failed'}], download_history_cursor: 'older'});
  await retry;
  const late = context.loadOlderImports();
  assert.equal(requests[2].url, '/api/downloads/history?before=older');
  context.resetImportHistory();
  requests[2].resolve({downloads: [{id: 'stale'}], download_history_cursor: null});
  await late;
  assert.equal(vm.runInContext('olderImports', context), null);
  assert.equal(vm.runInContext('historyPending', context), false);
});
