"""Image-edit HTTP, upload, lifecycle and Qwen native-call contract regressions."""
from support import fixture_png
import base64
import copy
import io
import json
import sys
import tempfile
import types
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest.mock import Mock, patch
from PIL import Image
import test_http
from lazyrig.config import restore_settings
from test_core import wait_job
from test_handoff import FixtureWorkers
from test_vision_mtp import image_url
from lazyrig.image_edit import capabilities, parse_multipart
from lazyrig.worker import _child, _native_image


def export_fixture(root, qwen=True):
    root = Path(root); root.mkdir(exist_ok=True)
    (root/'model_index.json').write_text(json.dumps({'_class_name':'QwenImage21Pipeline' if qwen else 'StableDiffusionPipeline'}))
    for name in ('vae_encoder','vision_encoder','text_encoder_i2i'):
        (root/name).mkdir(exist_ok=True)
        for suffix in ('xml','bin'):
            (root/name/('openvino_model.'+suffix)).write_bytes(b'Contract fixture, not model weights')
    return root


def klein_export_fixture(root):
    """Write the layout used by a native Klein export, with placeholder IR pairs."""
    root = Path(root)
    root.mkdir(exist_ok=True)
    index = {'_class_name': 'Flux2KleinPipeline', 'is_distilled': True,
             'text_encoder': ['transformers', 'Qwen3ForCausalLM'],
             'transformer': ['diffusers', 'Flux2Transformer2DModel'],
             'vae': ['diffusers', 'AutoencoderKLFlux2']}
    (root / 'model_index.json').write_text(json.dumps(index))
    for name in ('transformer', 'text_encoder', 'vae_encoder', 'vae_decoder', 'tokenizer'):
        component = root / name
        component.mkdir()
        (component / 'config.json').write_text('{}')
        stem = 'openvino_tokenizer' if name == 'tokenizer' else 'openvino_model'
        for extension in ('xml', 'bin'):
            (component / f'{stem}.{extension}').write_bytes(b'contract fixture')
    (root / 'scheduler').mkdir()
    (root / 'scheduler' / 'scheduler_config.json').write_text('{"_class_name":"FlowMatchEulerDiscreteScheduler"}')
    return root


def full_qwen_fixture(root, sigmas=None):
    root = export_fixture(root)
    (root / 'scheduler').mkdir()
    (root / 'scheduler/scheduler_config.json').write_text('{}')
    for name in ('transformer', 'vae_decoder'):
        component = root / name
        component.mkdir()
        for suffix in ('xml', 'bin'):
            (component / ('openvino_model.' + suffix)).write_bytes(b'Contract fixture')
    if sigmas:
        index = root / 'model_index.json'
        index.write_text(json.dumps({**json.loads(index.read_text()), 'sample_sigmas': sigmas}))
    return root


def multipart(fields, files):
    boundary='lazyrig-edit-test-boundary'
    chunks=[]
    for name,value in fields:
        chunks.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'.encode())
    for name,data in files:
        chunks.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"; filename="../../source.png"\r\nContent-Type: image/png\r\n\r\n'.encode()+data+b'\r\n')
    chunks.append(f'--{boundary}--\r\n'.encode())
    return 'multipart/form-data; boundary='+boundary,b''.join(chunks)


class EditWorkers(FixtureWorkers):
    def __call__(self,mode,model,timeout,cancelled):
        worker=super().__call__(mode,model,timeout,cancelled)
        run=worker.run
        def edit_run(payload,timeout,cancelled):
            if payload['action']!='image_edit':
                yield from run(payload,timeout,cancelled)
                return
            self.calls.append(copy.deepcopy(payload))
            with Image.open(payload['input_images'][0]['path']) as image:
                assert image.mode == 'RGB'
            fixture_png(payload['output_path'], 'EDIT CONTRACT FIXTURE', payload['width'], payload['height'])
            yield {'kind':'progress','step':1,'steps':payload['steps']}
            yield {'kind':'result','path':payload['output_path']}
        worker.run=edit_run
        return worker


class ImageEditHTTPTests(unittest.TestCase):
    setUp=test_http.HTTPTests.setUp
    tearDown=test_http.HTTPTests.tearDown
    request=test_http.HTTPTests.request
    json=test_http.HTTPTests.json

    def fixture(self):
        self.service.config['models'][1]['path']=str(export_fixture(Path(self.temp.name)/'edit-model'))
        self.service.config['models'][1]['runtime_profile']='qwen-image-21'
        self.workers=EditWorkers([])
        self.service.scheduler.factory=self.workers

    def body(self,**extra):
        return {'model':'qwen-image','prompt':'Add a scarf while preserving the subject.','image':image_url(),'steps':2,**extra}

    def upload(self,fields=None,files=None,path='/v1/images/edits',headers=None):
        raw=base64.b64decode(image_url().split(',',1)[1])
        content_type,data=multipart(fields or [('model','qwen-image'),('prompt','Add a scarf.'),('n','1'),('size','512x512')],files or [('image',raw)])
        return urllib.request.urlopen(urllib.request.Request(self.base+path,data,{'Content-Type':content_type,**(headers or {})}),timeout=15)

    def test_hermes_multipart_edits_default_to_base64_and_restore_chat(self):
        self.fixture()
        self.service.config['models'][1]['restore_text_after_image'] = True
        wait_job(self.service,self.service.control('qwen-chat','load')['id'])
        with self.upload() as response:
            result=json.load(response)
        self.assertEqual(result['x_operation'],'edit')
        self.assertIn(b'EDIT CONTRACT FIXTURE',base64.b64decode(result['data'][0]['b64_json']))
        self.assertEqual(self.workers.calls[-1]['action'],'image_edit')
        self.assertNotIn('strength',self.workers.calls[-1])
        wait_job(self.service, result['x_job_id'])
        self.assertEqual(set(self.service.scheduler.resident),{'qwen-chat'})
        self.assertEqual(self.workers.lifecycle,[('load','qwen-chat'),('close','qwen-chat'),('load','qwen-image'),('close','qwen-image'),('load','qwen-chat')])
        self.assertNotIn('input_images',result['x_artifacts'][0])
        self.assertNotIn('base64',json.dumps(self.service.store.job(result['x_job_id'])))

    def test_generation_edit_generation_switch_closes_old_pipeline_and_reuses_edit(self):
        self.fixture()
        self.service.config['models'][1]['keep_image_model_loaded'] = True
        plain={'model':'qwen-image','prompt':'A lake','steps':1}
        self.json('/v1/images/generations',plain)
        self.json('/v1/images/edits',self.body())
        self.json('/v1/images/edits',self.body())
        self.json('/v1/images/generations',plain)
        self.assertEqual([c['action'] for c in self.workers.calls],['image','image_edit','image_edit','image'])
        self.assertEqual(self.workers.lifecycle,[('load','qwen-image'),('close','qwen-image'),('load','qwen-image'),('close','qwen-image'),('load','qwen-image')])

    def test_async_json_saved_result_and_authenticated_cors(self):
        self.fixture()
        self.service.config.update(api_key='test-edit-key-1234567890',browser_access='api-key')
        headers={'Origin':'https://frontend.example','Authorization':'Bearer test-edit-key-1234567890'}
        request=urllib.request.Request(self.base+'/v1/images/edits',method='OPTIONS',headers={
            'Origin':headers['Origin'],'Access-Control-Request-Method':'POST','Access-Control-Request-Headers':'authorization,content-type'})
        with urllib.request.urlopen(request) as response:self.assertEqual(response.status,204)
        with self.upload(path='/api/image/edits',headers=headers) as response:
            self.assertEqual(response.status,202)
            self.assertEqual(response.headers['Access-Control-Allow-Origin'],headers['Origin'])
            receipt=json.load(response)
        self.assertEqual(wait_job(self.service,receipt['id'])['status'],'completed')
        with self.request(receipt['result_url'],headers=headers) as response:result=json.load(response)
        self.assertIn('b64_json',result['data'][0])
        with self.request('/v1/images/edits',self.body(quality='high',input_fidelity='high'),{**headers,'Prefer':'respond-async'}) as response:
            self.assertEqual(response.status,202); second=json.load(response)
        job=wait_job(self.service,second['id'])
        self.assertEqual(job['status'],'completed')
        self.assertEqual(len(job['parameter_notes']),2)
        with self.assertRaises(urllib.error.HTTPError) as error:self.request('/v1/images/edits',self.body(),{'Origin':headers['Origin']})
        self.assertEqual(error.exception.code,401)

    def test_json_public_source_and_local_artifact_reuse(self):
        self.fixture()
        raw=base64.b64decode(image_url().split(',',1)[1])
        with patch('lazyrig.vision.fetch_image',return_value=raw) as fetch:
            result=self.json('/v1/images/edits',self.body(image='https://images.example/source.png',response_format='url'))
            fetch.assert_called_once_with('https://images.example/source.png')
        self.assertTrue(result['data'][0]['url'].startswith(self.base+'/artifacts/'))
        name='a'*32+'.png';(self.service.store.directory/'artifacts'/name).write_bytes(raw)
        for url in ('/artifacts/'+name,self.base+'/artifacts/'+name):
            with patch('lazyrig.vision.fetch_image',side_effect=AssertionError('Own artifact must not use HTTP')):
                self.assertEqual(self.json('/v1/images/edits',self.body(image=url))['x_operation'],'edit')

    def test_random_edit_seeds_are_recorded_once_and_explicit_seeds_remain_exact(self):
        self.fixture()
        # Existing fixed model preferences survive an upgrade. Clients can
        # explicitly request fresh noise without rewriting those preferences.
        self.service.config['models'][1].setdefault('generation',{})['seed']=42
        body=self.body(seed=-1,response_format='url')
        headers={'Idempotency-Key':'random-edit-once'}
        with patch('lazyrig.service.secrets.randbelow',side_effect=[12345,777]) as random:
            with self.request('/v1/images/edits',body,headers) as response:first=json.load(response)
            wait_job(self.service,first['x_job_id'])
            with self.request('/v1/images/edits',body,headers) as response:retry=json.load(response)
            second=self.json('/v1/images/edits',body)
            wait_job(self.service,second['x_job_id'])
            fixed=self.json('/v1/images/edits',self.body(seed=0))
        self.assertEqual(first['x_job_id'],retry['x_job_id'])
        self.assertEqual([first['x_seed'],retry['x_seed'],second['x_seed'],fixed['x_seed']],[12345,12345,777,0])
        self.assertEqual(random.call_count,2)
        self.assertEqual([c['seed'] for c in self.workers.calls],[12345,777,0])
        self.assertEqual(first['x_artifacts'][0]['seed'],12345)

    def test_qwen_order_and_metadata_through_json_and_repeated_multipart(self):
        self.fixture()
        red = image_url()
        blue = image_url('blue', (24, 36))
        body = self.body(image=[red, {'image_url': {'url': blue}}], seed=7)
        headers = {'Idempotency-Key': 'ordered-edit'}
        with self.request('/v1/images/edits', body, headers) as response:
            first = json.load(response)
        wait_job(self.service, first['x_job_id'])
        inputs = self.workers.calls[-1]['input_images']
        self.assertEqual([(r['width'], r['height']) for r in inputs], [(32, 20), (24, 36)])
        hashes = [r['sha256'] for r in inputs]
        self.assertEqual(len(set(hashes)), 2)
        self.assertEqual(first['x_artifacts'][0]['source_images_sha256'], hashes)
        self.assertEqual(first['x_artifacts'][0]['source_image_sha256'], hashes[0])
        with self.request('/v1/images/edits', body, headers) as response:
            self.assertEqual(json.load(response)['x_job_id'], first['x_job_id'])
        with self.assertRaises(urllib.error.HTTPError) as conflict:
            self.request('/v1/images/edits', {**body, 'image': [blue, red]}, headers)
        self.assertEqual(conflict.exception.code, 409)
        self.assertEqual(len(self.workers.calls), 1)
        for field in ('image', 'image[]'):
            files = [(field, base64.b64decode(url.split(',')[1])) for url in (blue, red)]
            with self.upload(files=files, path='/api/image/edits') as response:
                receipt = json.load(response)
            self.assertEqual(wait_job(self.service, receipt['id'])['status'], 'completed')
            metadata = self.json(receipt['result_url'])['x_artifacts'][0]
            self.assertEqual(metadata['source_images_sha256'], hashes[::-1])
            self.assertEqual(metadata['source_image_sha256'], hashes[1])

    def test_qwen_ten_references_and_invalid_later_source(self):
        self.fixture()
        urls = [image_url((i, 0, 255 - i)) for i in range(10)]
        self.json('/v1/images/edits', self.body(image=urls))
        inputs = self.workers.calls[-1]['input_images']
        self.assertEqual(len({r['sha256'] for r in inputs}), 10)
        for i, item in enumerate(inputs):
            with Image.open(item['path']) as image:
                self.assertEqual(image.getpixel((0, 0)), (i, 0, 255 - i))
        with self.assertRaises(urllib.error.HTTPError) as bad:
            self.request('/v1/images/edits', self.body(image=[urls[0], 'data:image/png;base64,aGVsbG8=']))
        self.assertIn('Picture 2', json.load(bad.exception)['error']['message'])
        size = len(base64.b64decode(urls[0].split(',')[1]))
        with patch('lazyrig.image_edit.MAX_TOTAL_BYTES', size + 1), self.assertRaises(urllib.error.HTTPError) as large:
            self.request('/v1/images/edits', self.body(image=urls[:2]))
        self.assertIn('Picture 2', json.load(large.exception)['error']['message'])
        self.assertEqual(len(self.workers.calls), 1)

    def test_invalid_edit_options_fail_before_worker_load(self):
        self.fixture()
        invalid=[{'image':[]},{'image':[image_url()]*11},{'image':'http://127.0.0.1/private'},
                 {'image':'file:///client/source.png'},{'image':'data:image/png;base64,aGVsbG8='},
                 {'strength':.8},{'mask':image_url()},{'n':2},{'output_format':'webp'},
                 {'background':'transparent'},{'image_url':image_url()},{'size':'1536x1024'}]
        for extra in invalid:
            with self.subTest(fields=list(extra)),self.assertRaises(urllib.error.HTTPError) as error:
                self.request('/v1/images/edits',self.body(**extra))
            self.assertEqual(error.exception.code,400)
        self.assertFalse(self.workers.lifecycle)
        self.assertFalse(self.service.store.jobs())

    def test_edit_capabilities_follow_complete_export_and_classic_strength(self):
        self.fixture()
        model=self.service.model('qwen-image');self.assertTrue(capabilities(model)['available'])
        self.assertFalse(capabilities(model)['supports_strength'])
        rows=self.json('/v1/models')['data'];entry=next(m for m in rows if m['id']=='qwen-image')
        self.assertEqual(entry['image_editing']['max_input_images'], 10)
        self.assertTrue(entry['capabilities']['image_editing']);self.assertEqual(entry['input_modalities'],['text','image'])
        missing=Path(model['path'])/'text_encoder_i2i/openvino_model.bin';missing.unlink()
        self.assertFalse(capabilities(model)['available'])
        with self.assertRaises(urllib.error.HTTPError) as error:self.request('/v1/images/edits',self.body())
        self.assertIn('text_encoder_i2i',error.exception.read().decode())
        classic=export_fixture(Path(self.temp.name)/'classic',False)
        self.service.config['models'][1].update(path=str(classic),runtime_profile='default')
        self.json('/api/settings',{'model':'qwen-image','generation':{'strength':.6}})
        self.json('/v1/images/edits',self.body())
        self.assertEqual(self.workers.calls[-1]['strength'],.6)
        self.assertEqual(capabilities(self.service.model('qwen-image'))['max_input_images'], 1)
        with self.assertRaises(urllib.error.HTTPError) as too_many:
            self.request('/v1/images/edits', self.body(image=[image_url(), image_url('blue')]))
        self.assertIn('exactly one', json.load(too_many.exception)['error']['message'])
        self.assertEqual(len(self.workers.calls), 1)


    def test_klein_edit_canvas_follows_reference_for_automatic_and_omitted_size(self):
        export = klein_export_fixture(Path(self.temp.name) / 'klein')
        self.json('/api/models', {'id': 'klein', 'path': str(export), 'device': 'TEST.GPU',
                                  'generation': {'width': 512, 'height': 512}})
        self.service.scheduler.factory = workers = EditWorkers([])
        cases = [
            ((1280, 720), {'size': 'auto'}, (1024, 576)),
            ((720, 1280), {}, (576, 1024)),
            ((768, 512), {}, (768, 512)),
            ((32, 24), {}, (384, 288)),
            ((777, 777), {}, (784, 784)),
            ((1280, 720), {'size': '512x512'}, (512, 512)),
        ]
        for source, options, expected in cases:
            with self.subTest(source=source, options=options):
                result = self.json('/v1/images/edits', self.body(model='klein', image=image_url(size=source), **options))
                call, artifact = workers.calls[-1], result['x_artifacts'][0]
                self.assertEqual((call['input_images'][0]['width'], call['input_images'][0]['height']), source)
                self.assertEqual((call['width'], call['height']), expected)
                self.assertEqual((artifact['width'], artifact['height']), expected)
                with Image.open(io.BytesIO(base64.b64decode(result['data'][0]['b64_json']))) as png:
                    self.assertEqual(png.size, expected)
        generation = self.json('/v1/images/generations', {'model': 'klein', 'prompt': 'A box', 'steps': 1})
        canvas = generation['x_artifacts'][0]
        self.assertEqual((canvas['width'], canvas['height']), (512, 512))

    def test_klein_multipart_respects_orientation_grid_and_configured_limits(self):
        export = klein_export_fixture(Path(self.temp.name) / 'klein')
        self.json('/api/models', {'id': 'klein', 'path': str(export), 'device': 'TEST.GPU',
                                  'max_width': 1024, 'max_height': 768})
        self.service.scheduler.factory = workers = EditWorkers([])
        buffer = io.BytesIO()
        with Image.new('RGB', (1200, 800)) as photo:
            exif = photo.getexif()
            exif[274] = 6
            photo.save(buffer, 'JPEG', exif=exif)
        with self.upload(fields=[('model', 'klein'), ('prompt', 'Recolor the box')],
                         files=[('image', buffer.getvalue())]) as response:
            artifact = json.load(response)['x_artifacts'][0]
        self.assertEqual((artifact['width'], artifact['height']), (512, 768))

        result = self.json('/v1/images/edits', self.body(model='klein', image=image_url(size=(991, 660))))
        width, height = (result['x_artifacts'][0][key] for key in ('width', 'height'))
        self.assertEqual((width % 16, height % 16), (0, 0))
        self.assertLessEqual(width, 1024)
        self.assertLessEqual(height, 768)
        self.assertAlmostEqual(width / height, 991 / 660, delta=.055)
        result = self.json('/v1/images/edits', self.body(model='klein', image=image_url(size=(1800, 300))))
        artifact = result['x_artifacts'][0]
        self.assertEqual((artifact['width'], artifact['height']), (1024, 256))
        self.assertIn('1800x300 canvas to 1024x256', ' '.join(result['x_parameter_notes']))
        self.assertEqual(len(workers.calls), 3)

    def test_native_klein_edit_from_registered_model_uses_one_rgb_reference(self):
        import numpy as np
        import openvino as ov

        root = klein_export_fixture(Path(self.temp.name) / 'klein')
        registration = self.json('/api/models', {'id': 'klein', 'path': str(root), 'device': 'TEST.GPU'})
        edit = registration['inspection']['image_editing']
        self.assertEqual((edit['kind'], edit['max_input_images']), ('flux2-klein', 1))
        self.assertFalse(edit['supports_strength'])
        self.assertFalse(edit['supports_mask'])
        self.assertFalse(edit['supports_negative_prompt'])
        row = next(m for m in self.json('/v1/models')['data'] if m['id'] == 'klein')
        self.assertEqual(row['input_modalities'], ['text', 'image'])
        self.assertTrue(row['capabilities']['image_editing'])

        # Simulate settings persisted before Klein was recognised as an edit model.
        registered = next(m for m in self.service.config['models'] if m['id'] == 'klein')
        registered['generation'] = {'negative_prompt': 'blur', 'guidance_scale': 3.5}
        self.service.settings_path.write_text(json.dumps(self.service.config))
        restored = restore_settings(copy.deepcopy(self.service.config))
        old_model = next(m for m in restored['models'] if m['id'] == 'klein')
        self.assertEqual(old_model['generation'], {'guidance_scale': 3.5})
        workers = EditWorkers([])
        self.service.scheduler.factory = workers
        result = self.json('/v1/images/edits', self.body(model='klein', seed=731))
        request, = workers.calls
        self.assertEqual(request['action'], 'image_edit')
        self.assertEqual(result['x_artifacts'][0]['source_image_sha256'], request['input_images'][0]['sha256'])

        # The strict signature catches accidental forwarding of strength,
        # a mask, adapters, negative prompts or Qwen-specific encoder options.
        def generate(prompt, image, *, width, height, num_inference_steps, num_images_per_prompt,
                     rng_seed, guidance_scale, callback):
            self.assertIsInstance(image, ov.Tensor)
            self.assertEqual(list(image.shape), [1, 20, 32, 3])
            self.assertEqual(tuple(image.data[0, 0, 0]), (255, 0, 0))
            self.assertEqual((prompt, rng_seed, guidance_scale), (request['prompt'], 731, 3.5))
            self.assertEqual((num_inference_steps, num_images_per_prompt), (2, 1))
            for step in range(num_inference_steps):
                callback(step, num_inference_steps, None)
            return ov.Tensor(np.zeros((1, height, width, 3), dtype=np.uint8))

        request['output_path'] = str(Path(self.temp.name) / 'worker-result.png')
        inference = _native_image(Mock(), types.SimpleNamespace(generate=generate), registered, request)
        self.assertEqual((inference['pipeline'], inference['reference_count']), ('Image2ImagePipeline', 1))
        self.assertTrue(Path(request['output_path']).is_file())

    def test_klein_rejects_unsupported_edits_before_a_job_or_worker_is_created(self):
        root = klein_export_fixture(Path(self.temp.name) / 'klein')
        self.json('/api/models', {'id': 'klein', 'path': str(root), 'device': 'TEST.GPU'})
        workers = EditWorkers([])
        self.service.scheduler.factory = workers
        cases = [
            ({'image': [image_url(), image_url('blue')]}, 'one'),
            ({'strength': .8}, 'strength'),
            ({'mask': image_url()}, 'mask'),
            ({'negative_prompt': 'blur', 'guidance_scale': 3.5}, 'negative'),
        ]
        for options, reason in cases:
            with self.subTest(fields=list(options)), self.assertRaises(urllib.error.HTTPError) as bad:
                self.request('/v1/images/edits', self.body(model='klein', **options))
            self.assertEqual(bad.exception.code, 400)
            self.assertIn(reason, json.load(bad.exception)['error']['message'].lower())

        (root / 'vae_encoder' / 'openvino_model.bin').unlink()
        model = self.service.model('klein')
        self.assertFalse(capabilities(model)['available'])
        with self.assertRaises(urllib.error.HTTPError) as missing:
            self.request('/v1/images/edits', self.body(model='klein'))
        self.assertIn('vae_encoder', json.load(missing.exception)['error']['message'])
        self.assertFalse(workers.lifecycle)
        self.assertFalse(self.service.store.jobs())


class MultipartTests(unittest.TestCase):
    def test_file_array_alias_and_malformed_or_duplicate_fields(self):
        content_type,data=multipart([('model','qwen-image'),('steps','4'),('guidance_scale','1.0')],[('image[]',b'png bytes')])
        parsed=parse_multipart(content_type,data)
        self.assertEqual(parsed['image[]'],[b'png bytes']);self.assertEqual(parsed['steps'],4)
        self.assertEqual(parsed['guidance_scale'],1.0)
        for fields,files in [([('model','a'),('model','b')],[]),([('steps','nan')],[]),([],[('mask',b'mask')])]:
            with self.assertRaises(ValueError):parse_multipart(*multipart(fields,files))
        with self.assertRaises(ValueError):parse_multipart('multipart/form-data',b'missing boundary')


class NativeEditContractTests(unittest.TestCase):
    def test_qwen_decoder_shape_error_preserves_the_native_detail_and_actual_target(self):
        detail = 'Reshape __module.decoder.up_blocks.1.upsampler: [0,0,0,0] is incompatible with input shape'
        pipeline = types.SimpleNamespace(generate=lambda *a, **kw: None)
        model = {'runtime_profile':'qwen-image-21', 'device':'GPU.0', '_placement':{'target':'GPU.1'}}
        request = {'action':'image', 'prompt':'bench', 'width':512, 'height':512, 'steps':8, 'seed':7}
        with patch.object(pipeline, 'generate', side_effect=RuntimeError(detail)):
            with self.assertRaises(RuntimeError) as caught:
                _native_image(None, pipeline, model, request)
        self.assertIn('Qwen VAE decoder shape error on GPU.1 at 512×512', str(caught.exception))
        self.assertIn(detail, str(caught.exception))

    def test_qwen_worker_uses_image_pipeline_rgb_conditioning_and_native_seed_without_strength(self):
        import numpy as np
        import openvino as ov
        with tempfile.TemporaryDirectory() as directory:
            source=Path(directory)/'source.png';Image.new('RGB',(32,20),'red').save(source)
            output=Path(directory)/'output.png';calls=[];events=[]
            class Pipeline:
                def __init__(self,*args,**kwargs):calls.append(('construct',args,kwargs))
                def generate(self,prompt,image,**kwargs):
                    calls.append(('generate',prompt,kwargs))
                    self.assertion=image.data.copy()
                    assert image.shape==[1,20,32,3]
                    assert tuple(image.data[0,0,0])==(255,0,0)
                    assert 'strength' not in kwargs and kwargs['rng_seed']==42 and 'generator' not in kwargs
                    assert kwargs['max_sequence_length']==512 and kwargs['negative_prompt']=='blur'
                    kwargs['callback'](0,2,None)
                    kwargs['callback'](1,2,None)
                    return ov.Tensor(np.zeros((1,256,256,3),dtype=np.uint8))
            class Connection:
                sent=False
                def send(self,event):events.append(event)
                def recv(self):
                    if self.sent:raise EOFError()
                    self.sent=True
                    return {'action':'image_edit','input_images':[{'path':str(source)}],'prompt':'Add a scarf',
                            'width':256,'height':256,'steps':2,'seed':42,'guidance_scale':4.0,
                            'max_sequence_length':512,'negative_prompt':'blur','output_path':str(output)}
                def close(self):pass
            fake=types.SimpleNamespace(LLMPipeline=object,VLMPipeline=object,Text2ImagePipeline=object,
                                       Image2ImagePipeline=Pipeline)
            model={'pipeline':'image','_image_operation':'edit','path':directory,'device':'CPU','runtime_profile':'qwen-image-21'}
            with patch.dict(sys.modules,{'openvino_genai':fake}):_child(Connection(),'openvino',model)
            self.assertEqual([e['kind'] for e in events],
                             ['worker_diagnostics','ready','progress','progress','result'],events)
            self.assertEqual(events[-1]['inference']['denoising'], {'step':2,'steps':2,'callbacks':2})
            self.assertEqual(events[-1]['inference']['seed'],42)
            self.assertTrue(events[-1]['inference']['classifier_free_guidance'])
            self.assertEqual(calls[0][1],(directory,'CPU'))
            with Image.open(output) as im:self.assertEqual(im.size,(256,256))

    def test_multi_reference_encoder_accounts_for_pictures_and_keeps_an_explicit_limit(self):
        import numpy as np
        import openvino as ov

        class Pipeline:
            def get_generation_config(self):
                return types.SimpleNamespace(max_sequence_length=8192)

            def generate(self, prompt, pictures, **options):
                self.shapes = [list(pic.shape) for pic in pictures]
                self.colors = [tuple(pic.data[0, 0, 0]) for pic in pictures]
                self.encoder_limit = options['max_sequence_length']
                options['callback'](0, 1, None)
                return ov.Tensor(np.zeros((1, 256, 256, 3), dtype=np.uint8))

        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder)
            refs = []
            for name, size, color in [('base', (160, 96), 'red'), ('reference', (96, 160), 'blue')]:
                path = directory / (name + '.png')
                Image.new('RGB', size, color).save(path)
                refs.append({'path': str(path)})
            request = {'action': 'image_edit', 'input_images': refs, 'prompt': 'Use Picture 2.',
                       'steps': 1, 'seed': 42, 'width': 256, 'height': 256, 'output_path': str(directory/'out.png')}
            pipeline = Pipeline()
            fake = types.SimpleNamespace()
            for settings, expected in [({}, 8192 + 2 * 41 * 25), ({'max_sequence_length': 512}, 512)]:
                with self.subTest(settings=settings), patch.dict(sys.modules, {'openvino_genai': fake}):
                    result = _native_image(types.SimpleNamespace(send=lambda event: None), pipeline,
                                           {'runtime_profile': 'qwen-image-21'}, {**request, **settings})
                self.assertEqual(pipeline.encoder_limit, expected)
                self.assertEqual(result['max_sequence_length'], expected)
                self.assertEqual(pipeline.shapes, [[1, 96, 160, 3], [1, 160, 96, 3]])
                self.assertEqual(pipeline.colors, [(255, 0, 0), (0, 0, 255)])

    def test_partial_denoising_return_is_not_published_as_a_completed_image(self):
        import numpy as np
        import openvino as ov
        class Pipeline:
            def generate(self, prompt, **kwargs):
                kwargs['callback'](0,40,None)
                return ov.Tensor(np.zeros((1,256,256,3),dtype=np.uint8))
        with tempfile.TemporaryDirectory() as directory:
            output=Path(directory)/'output.png'
            request={'action':'image','prompt':'test','width':256,'height':256,'steps':40,'seed':12345,'output_path':str(output)}
            with self.assertRaisesRegex(RuntimeError,'1/40 denoising steps'):
                _native_image(types.SimpleNamespace(send=lambda event:None),Pipeline(),{'runtime_profile':'default'},request)
            self.assertFalse(output.exists())
            self.assertFalse(output.with_suffix('.png.part').exists())

    def test_klein_missing_final_callback_requires_complete_native_iterations_and_decoded_pixels(self):
        import numpy as np
        import openvino as ov

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            export = klein_export_fixture(root / 'klein')
            source = root / 'red.png'
            Image.new('RGB', (32, 20), 'red').save(source)
            model = {'pipeline': 'image', 'path': str(export), 'inspection': {'architecture': 'Flux2KleinPipeline'}}
            request = {'action': 'image_edit', 'prompt': 'Paint it blue.', 'input_images': [{'path': str(source)}],
                       'width': 256, 'height': 256, 'steps': 4, 'seed': 7}
            pixels = ov.Tensor(np.zeros((1, 256, 256, 3), dtype=np.uint8))
            # A stopped native request returns a scalar u8 tensor instead of an RGB image.
            stopped = ov.Tensor(ov.Type.u8, [])
            cases = [('complete', 3, 4, pixels), ('no_callbacks', 0, 4, pixels),
                     ('short', 3, 3, pixels), ('zero', 0, 0, pixels),
                     ('missing', 3, None, pixels), ('excess', 3, 5, pixels),
                     ('stopped', 3, 4, stopped)]
            for label, callbacks, count, returned in cases:
                with self.subTest(label=label):
                    def generate(prompt, image, **options):
                        for step in range(callbacks):
                            options['callback'](step, 4, None)
                        return returned

                    pipeline = types.SimpleNamespace(generate=generate)
                    if count is not None:
                        raw = types.SimpleNamespace(iteration_durations=[1.0] * count)
                        pipeline.get_performance_metrics = Mock(return_value=types.SimpleNamespace(raw_metrics=raw))
                    output = root / f'{label}.png'
                    request['output_path'] = str(output)
                    if label in {'complete', 'no_callbacks'}:
                        result = _native_image(Mock(), pipeline, model, request)
                        self.assertEqual(result['denoising']['step'], 4)
                        self.assertEqual(result['denoising']['steps'], 4)
                        self.assertEqual(result['denoising']['callbacks'], callbacks)
                        self.assertEqual(result['denoising']['last_callback_step'], callbacks)
                        self.assertEqual(result['denoising']['completion_source'], 'native_iteration_durations')
                        with Image.open(output) as image:
                            self.assertEqual(image.size, (256, 256))
                    else:
                        with self.assertRaises(RuntimeError):
                            _native_image(Mock(), pipeline, model, request)
                        self.assertFalse(output.exists())
                        self.assertFalse(output.with_suffix('.png.part').exists())


if __name__=='__main__':unittest.main(verbosity=2)
