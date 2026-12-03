"""Preserve the selected split output when GenAI attaches a Klein LoRA."""
import copy
from itertools import chain
import os
from pathlib import Path
import stat
import tempfile
from xml.etree import ElementTree as ET

from .placement_view import PlacementView
from .state_order import MAX_XML_BYTES


def normalize_split_inputs(xml):
    tree = ET.fromstring(xml)
    layers, edges = tree.find('layers'), tree.find('edges')
    if layers is None or edges is None:
        return xml
    nodes = {node.get('id'): node for node in layers}
    next_id = max((int(key) for key in nodes), default=-1) + 1
    changed = False
    for edge in list(edges):
        source, target = nodes[edge.get('from-layer')], nodes[edge.get('to-layer')]
        if (source.get('type') not in {'Split', 'VariadicSplit'} or target.get('type') != 'MatMul'
                or edge.get('to-port') != '0'):
            continue
        ports = source.findall('output/port')
        selected = next((p for p in ports if p.get('id') == edge.get('from-port')), None)
        if len(ports) < 2 or selected is None:
            continue
        dtype = {'FP32': 'f32', 'FP16': 'f16', 'BF16': 'bf16'}.get(selected.get('precision'))
        if dtype is None:
            continue
        # GenAI's LoRA MatMul rewrite asks the producer for its default output.
        # A same-type Convert gives it a single output for the selected branch.
        identifier = str(next_id)
        node = ET.SubElement(layers, 'layer', id=identifier, name='lazyrig_lora_split_port_' + identifier,
                             type='Convert', version='opset1')
        ET.SubElement(node, 'data', destination_type=dtype)
        for direction, port_id in [('input', '0'), ('output', '1')]:
            port = copy.deepcopy(selected)
            port.attrib = {'id': port_id, 'precision': selected.get('precision')}
            ET.SubElement(node, direction).append(port)
        ET.SubElement(edges, 'edge', {'from-layer': identifier, 'from-port': '1',
                                      'to-layer': edge.get('to-layer'), 'to-port': '0'})
        edge.set('to-layer', identifier)
        edge.set('to-port', '0')
        next_id += 1
        changed = True
    return ET.tostring(tree, encoding='utf-8', xml_declaration=True) if changed else xml


def _share_file(source, target, check):
    source = source.resolve(strict=True)
    # A Windows hardlink shares the source's read-only attribute. Removing it
    # would require changing that attribute on the registered weights.
    readonly = getattr(source.stat(), 'st_file_attributes', 0) & stat.FILE_ATTRIBUTE_READONLY
    if not readonly:
        try:
            os.link(source, target)
            return
        except OSError:
            pass
    try:
        target.symlink_to(source)
        return
    except OSError:
        pass
    with source.open('rb') as src, target.open('xb') as dst:
        while block := src.read(8 * 1024 * 1024):
            check()
            dst.write(block)


def prepare_klein_view(model, check):
    source = Path(model['path']).resolve(strict=True)
    transformer = Path('transformer/openvino_model.xml')
    check()
    with (source / transformer).open('rb') as stream:
        xml = stream.read(MAX_XML_BYTES + 1)
    if len(xml) > MAX_XML_BYTES:
        raise ValueError('Klein transformer XML exceeds the graph normalization size limit')
    check()
    normalized = normalize_split_inputs(xml)
    if normalized == xml:
        return model, None
    view = PlacementView(tempfile.mkdtemp(prefix='lazyrig-klein-lora-'))
    try:
        configs = (source / 'model_index.json', source / 'openvino_config.json')
        components = ('scheduler', 'text_encoder', 'tokenizer', 'transformer', 'vae', 'vae_encoder', 'vae_decoder')
        files = (entry for name in components for entry in (source / name).rglob('*'))
        for entry in chain(configs, files):
            check()
            if not entry.is_file():
                continue
            relative = entry.relative_to(source)
            target = view.path / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            if relative == transformer:
                target.write_bytes(normalized)
            else:
                _share_file(entry, target, check)
        check()
        return {**model, 'path': str(view.path)}, view
    except BaseException as exc:
        try:
            view.close()
        except BaseException as cleanup_error:
            exc.placement_view = view
            exc.placement_view_cleanup_error = cleanup_error
        raise
