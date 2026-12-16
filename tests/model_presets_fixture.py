"""Browser-independent fixture shared by model-preset tests."""
import copy
from pathlib import Path
from unittest.mock import patch

from lazyrig import long_context_dev as kv, runtime_overlay
from support import DEFAULT
from test_experimental_profiles import fixture
from test_server_contract import fixture_export
from test_image_edits import export_fixture
from test_image_settings import scheduler_file


def config(root, stack):
    export=root/'qwen4'
    export.mkdir()
    model,devices,layout=fixture(export)
    for stem in ('openvino_mtp_model','openvino_vision_embeddings_model','openvino_text_embeddings_model',
                 'openvino_tokenizer','openvino_detokenizer'):
        for ext in ('xml','bin'):
            (export/f'{stem}.{ext}').write_bytes(b'fixture')
    gpu=devices['devices'][0]
    gpu.update(total_memory_gib=23.334)
    devices['devices'].extend([dict(gpu,id='GPU.2',memory_adapter='adapter-B',budget_gib=23),
                               dict(gpu,id='GPU.0',memory_adapter='adapter-C',name='Intel Iris Xe',device_type='integrated')])
    model.update(inspection=dict(is_qwen4=True,weight_bits=4,declared_context_limit=1048576),
                 generation={'max_tokens':65536},context_limit=131072,memory_gib=22.5,
                 plugin_config={'KV_CACHE_PRECISION':'u4'},template_context={},
                 scheduler_config=dict(max_num_seqs=1,max_num_batched_tokens=2048,cache_size=0,
                                       dynamic_split_fuse=True,enable_prefix_caching=True))
    cfg=copy.deepcopy(DEFAULT)
    chat,image=cfg['models']
    fixture_export(root/'text')
    chat.update(id='other', name='Different text engine', device='GPU.1',path=str(root/'text'),
                generation={'temperature':.8,'max_tokens':128})
    pic=export_fixture(root/'image')
    scheduler_file(pic)
    for name in ('transformer','vae_decoder'):
        (pic/name).mkdir(exist_ok=True)
    image.update(path=str(pic), device='GPU.1',runtime_profile='qwen-image-21',
                 max_width=2752,max_height=2752,generation={'width':2048,'height':2048,'steps':40})
    cfg.update(devices, data_dir=str(root/'data'),models_dir=str(root),terminal_metrics=False)
    cfg['models'].append(model)
    def layout_for(path,*args,**kw):
        if Path(path)!=export:
            raise ValueError('Not a K/V fixture')
        return layout
    stack.enter_context(patch.object(kv,'_check_platform'))
    stack.enter_context(patch.object(kv,'_registered_layout',side_effect=layout_for))
    stack.enter_context(patch.object(kv,'_proof',return_value=root/'proof'))
    stack.enter_context(patch.object(runtime_overlay,'model_status',return_value={'status':'Unverified'}))
    return cfg
