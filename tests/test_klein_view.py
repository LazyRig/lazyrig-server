from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from xml.etree import ElementTree as ET

from lazyrig.klein_view import normalize_split_inputs, prepare_klein_view


GRAPH = b'''<net><layers>
 <layer id="2" name="split" type="VariadicSplit"><output>
   <port id="3" precision="FP32"><dim>2</dim></port>
   <port id="4" precision="FP32" names="selected"><dim>-1</dim></port>
 </output></layer>
 <layer id="5" name="projection" type="MatMul"/>
 </layers><edges>
 <edge from-layer="2" from-port="4" to-layer="5" to-port="0"/>
 <edge from-layer="2" from-port="3" to-layer="5" to-port="1"/>
 </edges></net>'''


class KleinViewTests(unittest.TestCase):
    def test_selected_output_port_and_weight_input_survive_normalization(self):
        normalized = normalize_split_inputs(GRAPH)
        tree = ET.fromstring(normalized)
        identity = tree.find("layers/layer[@type='Convert']")
        self.assertEqual(identity.find('data').get('destination_type'), 'f32')
        self.assertEqual(identity.find('output/port/dim').text, '-1')
        self.assertNotIn('names', identity.find('output/port').attrib)
        self.assertEqual([tuple(e.get(k) for k in ('from-layer','from-port','to-layer','to-port'))
                          for e in tree.findall('edges/edge')],
                         [('2','4','6','0'), ('2','3','5','1'), ('6','1','5','0')])
        self.assertIs(normalize_split_inputs(normalized), normalized)

    def test_export_and_weights_survive_fallback_copy_and_cleanup(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / 'transformer'
            source.mkdir()
            xml, weights = source/'openvino_model.xml', source/'openvino_model.bin'
            xml.write_bytes(GRAPH)
            weights.write_bytes(b'unchanged weights')
            (root/'model_index.json').write_text('{}')
            (root/'private-notes').write_text('outside runtime components')
            model = {'path': str(root), 'pipeline': 'image'}
            with patch('os.link', side_effect=OSError), patch.object(Path, 'symlink_to', side_effect=OSError):
                runtime, view = prepare_klein_view(model, lambda: None)
            try:
                self.assertEqual(model['path'], str(root))
                self.assertEqual(runtime['path'], str(view.path))
                self.assertFalse((view.path/'private-notes').exists())
                self.assertEqual((view.path/'transformer/openvino_model.bin').read_bytes(), weights.read_bytes())
                self.assertNotEqual((view.path/'transformer/openvino_model.xml').read_bytes(), GRAPH)
                self.assertEqual(xml.read_bytes(), GRAPH)
            finally:
                view.close()
            self.assertFalse(view.path.exists())
            self.assertEqual(weights.read_bytes(), b'unchanged weights')

    def test_unaffected_export_uses_original_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root/'transformer').mkdir()
            (root/'transformer/openvino_model.xml').write_bytes(GRAPH.replace(b'VariadicSplit', b'Parameter'))
            model = {'path': str(root)}
            runtime, view = prepare_klein_view(model, lambda: None)
            self.assertIs(runtime, model)
            self.assertIsNone(view)

    def test_cancelled_preparation_removes_partial_view(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root/'export'
            (source/'transformer').mkdir(parents=True)
            (source/'transformer/openvino_model.xml').write_bytes(GRAPH)
            (source/'model_index.json').write_text('{}')
            scratch = root/'partial'
            scratch.mkdir()

            def cancel_after_config():
                if (scratch/'model_index.json').exists():
                    raise RuntimeError('cancelled during preparation')

            with patch('tempfile.mkdtemp', return_value=str(scratch)):
                with self.assertRaisesRegex(RuntimeError, 'cancelled during preparation'):
                    prepare_klein_view({'path': str(source)}, cancel_after_config)
            self.assertFalse(scratch.exists())
            self.assertEqual((source/'transformer/openvino_model.xml').read_bytes(), GRAPH)
