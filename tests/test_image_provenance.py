"""Producer identity for saved images across restart and older databases."""
import tempfile
import unittest

from lazyrig.storage import Store, new_id


class ImageProvenanceTests(unittest.TestCase):
    def setUp(self):
        self.folder = self.enterContext(tempfile.TemporaryDirectory())
        self.store = Store(self.folder)
        self.addCleanup(lambda: self.store.close())
        self.sid = self.store.session()

    def save(self, *, model, artifact_fields=None, **values):
        jid = new_id()
        filename = f'{jid}.png'
        artifact = {'url': '/artifacts/' + filename, 'name': filename, **(artifact_fields or {})}
        (self.store.directory / 'artifacts' / filename).write_bytes(b'fixture')
        job = {'id': jid, 'created': 1, 'status': 'completed', 'session_id': self.sid,
               'model': model, 'prompt': 'fixture', 'artifacts': [artifact], **values}
        self.store.save_job(job)
        return jid, artifact

    def test_reopen_uses_persisted_snapshots_and_reconstructs_legacy_image_ids(self):
        new, _ = self.save(kind='chat', model='chat-model', image_model='image-a',
                           artifact_fields={'model': 'image-a', 'model_name': 'Image A at generation time'})
        chat, legacy = self.save(kind='chat', model='chat-model', image_model='previous-image')
        direct, _ = self.save(model='old-direct', request={'width': 512, 'steps': 8})
        unknown, _ = self.save(kind='chat', model='chat-only')
        self.store.append(self.sid, {'role': 'tool', 'name': 'edit_image', 'artifacts': [legacy]})
        self.store.append(self.sid, {'role': 'user', 'artifacts': [legacy]})
        self.store.close()
        self.store = Store(self.folder)

        listing = {r['job_id']: r for r in self.store.artifacts()}
        self.assertEqual((listing[new]['model'], listing[new]['model_name']),
                         ('image-a', 'Image A at generation time'))
        self.assertEqual(listing[direct]['model'], 'old-direct')
        self.assertEqual(listing[chat]['model'], 'previous-image')
        self.assertIsNone(listing[chat]['model_name'])
        self.assertIsNone(listing[unknown]['model'])
        self.assertNotIn('model', self.store.job(unknown)['artifacts'][0])
        summary = {j['id']: j for j in self.store.jobs(summary=True)}
        self.assertEqual(summary[direct]['artifacts'][0]['model'], 'old-direct')
        self.assertEqual(summary[chat]['artifacts'][0]['model'], 'previous-image')

        history = self.store.messages(self.sid, include_artifact_models=True)
        self.assertEqual(history[0]['artifacts'][0]['model'], 'previous-image')
        self.assertNotIn('model', history[1]['artifacts'][0])
        other = self.store.session()
        self.store.append(other, {'role': 'tool', 'name': 'generate_image', 'artifacts': [legacy]})
        self.assertNotIn('model', self.store.messages(other, include_artifact_models=True)[0]['artifacts'][0])
