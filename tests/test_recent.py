from pathlib import Path
import tempfile
from unittest import TestCase
from bitloom_cli import ggstage as g
from bitloom_cli.studio import Studio


class Recent(TestCase):
    def test_models_separated_and_forgotten(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            reg=root/'reg'
            cache=root/'cache'
            source=root/'input'
            links=[]
            expected=[]
            app=Studio(cache)
            for i in (1,2):
                source.write_bytes(b'GGUF'+bytes([i])*144)
                pin=g.pack(source,reg,[('raw',4),('Q4_K',144)])
                links.append(str(reg)+'#'+pin)
                # Studio persists canonical local paths, even with an aliased TMPDIR.
                expected.append(str(reg.resolve())+'#'+pin)
                app.connect(links[-1])
                app.state.update(name='old model',history=['private'])
            self.assertFalse(app.start('load','preview#'+links[0].split('#')[1]+'#116'))
            app.connect(links[0])
            self.assertEqual(app.state['history'],[])
            self.assertEqual(app.state['name'],'')
            self.assertFalse(list(cache.glob('*.gguf')))
            other=Studio(cache)
            self.assertEqual(other.state['recent'],expected)
            other.mutex.acquire()
            other.work('forget','')
            self.assertEqual(other.state['link'],'')
            self.assertFalse(Studio(cache).state['recent'])
            self.assertEqual(len(list(cache.glob('*.json'))),2)

    def test_low_memory_request(self):
        from unittest.mock import patch
        from bitloom_cli import studio
        with patch.object(studio,'api') as backend:
            studio.chat('test',[],low_memory=True)
            opts=backend.call_args.args[1]['options']
            self.assertEqual((opts['num_batch'],opts['num_ctx'],opts['use_mmap']),(32,1024,True))
            studio.chat('test',[])
            normal=backend.call_args.args[1]['options']
            self.assertNotIn('use_mmap',normal)
            self.assertEqual(normal['num_ctx'],2048)
