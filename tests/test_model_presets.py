"""Focused contracts for recipes, physical routing and runtime observation."""
import copy, ctypes, json, multiprocessing, os, sys, tempfile, threading, unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from lazyrig import model_presets as presets, long_context_dev as kv, placement, native_activity as live
from lazyrig.model_activity import model_inventory
from lazyrig.worker import ProcessWorker, Cancelled
from support import Service
from model_presets_fixture import config
from contextlib import ExitStack


class Recipes(unittest.TestCase):
    def setUp(self):
        stack=ExitStack()
        self.addCleanup(stack.close)
        root=Path(stack.enter_context(tempfile.TemporaryDirectory())).resolve()
        self.s=Service(config(root,stack))
        stack.callback(self.s.close)
        self.mid='fixture-name'
        self.m=self.s.model(self.mid)
        self.v={k:copy.deepcopy(self.m[k]) for k in presets.GENERAL|presets.TEXT|{'placement','pipeline','device'}}
        self.header={'model':self.mid,'scope':presets.summary(self.s.config,self.m)['scope']}
        self.s._commit_config(self.s.config)

    def call(self,**body):
        return self.s.model_presets({**self.header,**body})['presets']

    def test_restricted_input_and_builtins(self):
        before=self.s.settings_path.read_bytes()
        for name in ('Custom','128K context (default)','128K max context (default)','512K context K/V Offload','512K Manual','512K Auto','', 'X'*65,'bad\nname'):
            with self.subTest(name=name), self.assertRaises(ValueError):
                self.call(action='save',values=self.v,name=name)
        for identifier in ('stock','0','1','user-owned-by-someone-else'):
            for action in ('save','delete'):
                with self.subTest(identifier=identifier,action=action),self.assertRaises(ValueError):
                    self.call(action=action,id=identifier,revision=1,values=self.v,name='abc')
        for parts in ({'device':'FAKE'}, {'_worker_pid':0},{'path':'D:/test'},{'api_key':'hidden'},
            {'context_limit':-1}, {'task':'text-to-image'}, {'weights_path':'test'},
            {'template_context':{'nested':{'api-token':'private'}}}, {'template_context':{'nested':{'authorization':'private'}}}, {'plugin_config':{'API_KEY':'private'}},
            {'scheduler_config':{'invalid':1}}, {'name':'x'*40000}, {'enabled':1}):
            with self.subTest(fields=list(parts)),self.assertRaises((ValueError,TypeError)):
                self.call(action='save',name='dev',values={**self.v,**parts})
        self.assertEqual(self.s.settings_path.read_bytes(),before)

    def test_saved_name_preceding_new_recipe_remains_editable(self):
        with patch.object(presets, 'BUILTINS', {'Custom'}):
            row, = self.call(action='save', name='512K Auto', values=self.v)
        updated, = self.call(action='save', id=row['id'], revision=row['revision'],
                             name=row['name'], values={**self.v, 'name':'Existing user choice'})
        self.assertEqual(updated['id'], row['id'])
        self.assertEqual(updated['values']['name'], 'Existing user choice')
        self.assertEqual(self.call(action='delete', id=updated['id'], revision=updated['revision']), [])

    def test_isolated_atomic_and_stale(self):
        before=copy.deepcopy(self.s.config)
        with patch.object(self.s,'_apply_saved_settings',side_effect=AssertionError):
            row,=self.call(action='save',name='One',values=self.v)
            self.assertEqual(self.s.config['models'],before['models'])
            self.assertEqual(self.s.config['devices'],before['devices'])
            with self.assertRaises(ValueError):self.call(action='list',model='other')
            with self.assertRaises(ValueError):self.call(action='save',name=' one ',values=self.v)
            args={'id':row['id'],'revision':row['revision']}
            old=self.s.settings_path.read_bytes()
            with patch('pathlib.Path.replace',side_effect=OSError('test')),self.assertRaises(OSError):
                self.call(action='delete',**args)
            self.assertEqual(self.s.settings_path.read_bytes(),old)
            self.assertEqual(self.call(action='list'),[row])
            self.call(action='save',name='Two',values=self.v,**args)
            with self.assertRaises(ValueError):self.call(action='delete',**args)
            self.assertEqual(self.call(action='delete',id=row['id'],revision=2),[])
            self.assertEqual(self.s.config['models'],before['models'])
            self.assertNotIn(presets.KEY,self.s.model(self.mid))
            self.assertFalse(self.s.running or self.s.scheduler.resident)

    def test_move_keeps_expert_and_runtime_guard(self):
        body={'model':self.mid,kv.SWITCH:True,kv.ADAPTIVE:False,kv.SPLIT:4,kv.experts.FIELD:34,'context_limit':524288}
        self.s.settings(body)
        self.s.settings({'model':self.mid,kv.SWITCH:True,kv.TARGET:'GPU.2','expected_experimental_device':'GPU.1'})
        m=self.s.model(self.mid)
        self.assertEqual(m[kv.SPLIT],4)
        plan,=placement.prepare(m,self.s.config)
        self.assertEqual(plan['_placement']['target'],'GPU.2')
        self.assertEqual(plan['_placement']['devices'],['GPU.2','CPU'])
        self.assertEqual(plan['_placement']['properties']['MODEL_PROPERTIES']['language_model']['OFFLOAD_RATIO'],'34')
        self.assertEqual(kv.handshake(plan)['kv_ram_offload_banks'],4)
        data=self.s.settings_path.read_bytes()
        for bad in ('GPU.0','GPU.9','CPU','HETERO:GPU.2,CPU',None):
            with self.subTest(device=bad),self.assertRaises(ValueError):
                self.s.settings({**body,kv.TARGET:bad})
        with self.assertRaises(ValueError):self.s.settings({**body,'mtp':{'enabled':True}})
        with self.assertRaises(ValueError):self.s.settings({**body,'plugin_config':{'NUM_STREAMS':'1'}})
        with self.assertRaises(ValueError):
            self.s.settings({'model':self.mid,kv.SWITCH:True,kv.TARGET:'GPU.2','expected_experimental_device':'GPU.1'})
        self.assertEqual(data,self.s.settings_path.read_bytes())
        self.s.settings({'model':self.mid,kv.SWITCH:False})
        self.assertEqual(self.s.model(self.mid)['device'],'GPU.1')
        with self.assertRaises(ValueError):
            self.s.settings({'model':self.mid,kv.SWITCH:True,kv.TARGET:'GPU.1','expected_experimental_device':'GPU.1'})

def graph(root,family='qwen3_8'):
    root.mkdir(exist_ok=True)
    cfg={'model_type':family,'text_config':{'num_hidden_layers':64,'mtp_num_hidden_layers':1,
        'layer_types':['linear_attention']*48+['full_attention']*16},'vision_config':{'depth':27}}
    (root/'config.json').write_text(json.dumps(cfg))
    for name,labels in (
        ('language',[f'__module.model.language_model.layers.{i}.self_attn.q_proj' for i in range(64)]),
        ('vision_embeddings',[f'__module.blocks.{i}.attn.qkv' for i in range(27)]),
        ('text_embeddings',['ov_ext::embedding/Gather']),
        ('mtp',['__module.layers.0.self_attn.q','__module.layers.0.mlp.up'])):
        (root/f'openvino_{name}_model.xml').write_text(
            f'<net name="{name}"><layers>'+''.join(f'<layer name="{label}" type="MatMul"/>' for label in labels)+'</layers></net>')
    return {'path':str(root),'pipeline':'vlm','task':'text-generation','mtp':{'enabled':True}}

class Signal(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        self.ctx=multiprocessing.get_context('spawn')

    def test_family_independent_and_ambiguity(self):
        for family in ('qwen3_8','qwen4_moe','unknown_family_02'):
            model=graph(self.root/family,family)
            with patch.object(sys,'platform','win32'):
                self.assertTrue(live.eligible(model))
            inventory=model_inventory(model)
            self.assertEqual((inventory['block_count'],inventory['component_count']),(92,2))
            view=live.ActivityView(self.ctx,model)
            self.assertEqual(len(view.words),391)
            self.assertTrue(live.verified_draft_labels(model))
            self.assertEqual(live.graph_roles(model),(b'text_embeddings',b'mtp'))
            view.words[0]=1;view.words[1]=2
            for slot in (11,67,137,268,390):view.words[slot]=1
            snap=view.snapshot()
            self.assertEqual(snap['marks'],[['text:7',1],['text:63',1],['vision:8',1],['mtp_draft',1]])
            self.assertNotIn('bank:5',str(snap))
            view.words[1]=3
            self.assertTrue(view.snapshot()['changing_pass'])
            vis=Path(model['path'])/'openvino_vision_embeddings_model.xml'
            vis.write_text('<net><layer name="__module.model.layers.7.conflict"/></net>')
            self.assertNotIn(11,live.cells(model))
            self.assertIn(67,live.cells(model))
        model['mtp']['enabled']=False
        self.assertNotIn(390,live.cells(model))

    def test_ir_without_config_contiguous_only(self):
        model=graph(self.root)
        (self.root/'config.json').write_text('{}')
        plan=model_inventory(model)
        self.assertEqual(plan['block_count'],91)
        self.assertIn(67,live.cells(model))
        (self.root/'openvino_language_model.xml').write_text(
            '<layer name="model.layers.1.mlp"/><layer name="model.layers.3.mlp"/>')
        self.assertNotIn(7,live.cells(model))

    def test_worker_progress_is_numeric_bounded_cancel_and_result(self):
        v=live.ActivityView(self.ctx,{},observe=False)
        w=ProcessWorker.__new__(ProcessWorker)
        w.activity_view=v;w.activity_status='request'
        w.conn=SimpleNamespace(send=lambda *args:None)
        w.close=lambda:None
        w._attach_diagnostics=lambda e:None
        event=threading.Event()
        w._receive=lambda *a,**kw:iter([{'kind':'text','delta':'private prompt','generated_tokens':3},
                                         {'kind':'result','generated_tokens':5}])
        it=w.run({'action':'text'},120,event)
        self.assertEqual(next(it), {'kind':'text','text':'private prompt','generated_tokens':3})
        self.assertTrue(v.progress['active'])
        self.assertEqual(v.progress['marks'],[])
        self.assertNotIn('private',str(v.progress))
        list(it)
        self.assertEqual(v.progress['output_tokens'],5)
        self.assertFalse(v.progress['active'])
        previous=v.progress['pass_sequence']
        def interrupted(*a,**kw):
            yield {'kind':'progress','step':1,'steps':12,'simulated':True}
            yield {'kind':'progress','step':2,'steps':12,'simulated':False}
            raise Cancelled(worker_reusable=True)
        w._receive=interrupted
        it=w.run({'action':'image'},120,event)
        next(it)
        self.assertEqual(v.progress['marks'],[])
        next(it)
        self.assertEqual(v.progress['marks'],[['denoiser',2]])
        self.assertGreater(v.progress['pass_sequence'],previous)
        with self.assertRaises(Cancelled):next(it)
        self.assertFalse(v.progress['active'])
        self.assertEqual(v.progress['marks'],[])
        def fail(*args,**kw):
            raise RuntimeError('private error')
        w._receive=fail
        with self.assertRaises(RuntimeError):list(w.run({'action':'text'},120,event))
        self.assertFalse(v.progress['active'])
        self.assertNotIn('private',str(v.progress))
