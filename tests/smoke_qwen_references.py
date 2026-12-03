"""Run native Qwen-Image-2.1 edits against a supplied OpenVINO export."""
import argparse
import base64
import copy
import hashlib
import io
import json
import sys
import tempfile
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from PIL import Image
from lazyrig.config import SERVER_DEFAULT
from lazyrig.server import handler
from lazyrig.service import Service


def picture(size, color, stripe):
    with Image.new('RGB', size, color) as image, io.BytesIO() as buffer:
        image.paste(stripe, (0, 0, size[0] // 3, size[1]))
        image.save(buffer, 'PNG')
        return 'data:image/png;base64,' + base64.b64encode(buffer.getvalue()).decode()


def run(model_dir, device, reference_count):
    with tempfile.TemporaryDirectory(prefix='lazyrig-qwen-references-') as directory:
        config = {**copy.deepcopy(SERVER_DEFAULT), 'data_dir': directory,
                  'devices': [{'id': device, 'name': device, 'policy': 'exclusive', 'budget_gib': 8}]}
        service = Service(config)
        http = ThreadingHTTPServer(('127.0.0.1', 0), handler(service))
        thread = threading.Thread(target=http.serve_forever, daemon=True)
        thread.start()

        def api(path, body=None):
            data = json.dumps(body).encode() if body is not None else None
            request = urllib.request.Request(f'http://127.0.0.1:{http.server_port}' + path,
                                             data, {'Content-Type': 'application/json'})
            try:
                with urllib.request.urlopen(request, timeout=900) as response:
                    return json.load(response)
            except urllib.error.HTTPError as error:
                raise RuntimeError(error.read().decode()) from error

        def edit(images):
            result = api('/v1/images/edits', {'model': 'qwen-edit', 'prompt': 'Apply the colors of Picture 2 to Picture 1.',
                         'image': images, 'size': '256x256', 'seed': 42, 'steps': 2})
            artifact, inference = result['x_artifacts'][0], result['x_inference']
            assert inference['runtime_source'] == 'server' and inference['random_generator'] == 'OpenVINO'
            assert inference['returned_normally'] and inference['denoising']['step'] == 2, inference
            hashes = artifact['source_images_sha256']
            assert inference['reference_count'] == len(hashes) == (len(images) if isinstance(images, list) else 1)
            assert artifact['source_image_sha256'] == hashes[0]
            raw = base64.b64decode(result['data'][0]['b64_json'])
            with Image.open(io.BytesIO(raw)) as image:
                assert image.format == 'PNG' and image.size == (256, 256)
                digest = hashlib.sha256(image.convert('RGB').tobytes()).hexdigest()
            print(f'{len(hashes)} reference(s), seed 42, RGB SHA-256 {digest}', flush=True)
            return hashes, digest

        try:
            adapter = {'id': 'qwen-edit', 'path': str(Path(model_dir).resolve()), 'device': device,
                       'memory_gib': 2, 'keep_image_model_loaded': True,
                       'generation': {'width': 256, 'height': 256, 'steps': 2}}
            if device == 'CPU':
                adapter['plugin_config'] = {'INFERENCE_NUM_THREADS': 2}
            api('/api/models', adapter)
            row = next(m for m in api('/v1/models')['data'] if m['id'] == adapter['id'])
            assert row['image_editing']['max_input_images'] == 10, row
            base = picture((160, 96), 'red', 'white')
            reference = picture((96, 160), 'green', 'blue')
            replacement = picture((96, 160), 'black', 'yellow')
            original, first = edit([base, reference])
            changed, second = edit([base, replacement])
            other_subject = picture((160, 96), 'purple', 'cyan')
            changed_subject, subject_output = edit([other_subject, reference])
            assert changed_subject[0] != original[0] and changed_subject[1] == original[1]
            assert first != subject_output, 'Changing only Picture 1 did not change output pixels'
            repeated, third = edit([base, reference])
            single, _ = edit(base)
            assert original[0] == changed[0] == single[0] and original[1] != changed[1]
            assert original == repeated and first == third, 'Fixed-seed control differed'
            assert first != second, 'Changing Picture 2 did not change output pixels'
            if reference_count > 2:
                additional = [picture((96, 96), (20*i, 10*i, 0), 'white') for i in range(reference_count - 2)]
                hashes, _ = edit([base, reference, *additional])
                assert len(set(hashes)) == reference_count
            print('PASS: changing either reference alone changed the output pixels; repeating the original pair reproduced them.')
        finally:
            http.shutdown()
            http.server_close()
            thread.join(3)
            service.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-dir', required=True)
    parser.add_argument('--device', default='CPU')
    parser.add_argument('--reference-count', type=int, choices=range(2, 11), default=2,
                        help='Also render this many distinct references using the same model and seed')
    args = parser.parse_args()
    run(args.model_dir, args.device, args.reference_count)
