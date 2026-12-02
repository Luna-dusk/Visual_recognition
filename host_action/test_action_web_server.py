"""Protect the single ESP32 stream and freshness of browser action output."""
import json
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from action_web_server import CameraBroker, ActionWorker, ChatError, ChatService


class WebServerTests(unittest.TestCase):
    def test_browser_and_model_share_one_upstream_connection(self):
        capture = Mock()
        factory = Mock(return_value=capture)
        broker = CameraBroker('http://192.0.2.1', capture_factory=factory)
        broker.request = Mock(return_value=(b'{"active":false}', 'application/json'))
        with broker.subscribe() as browser:
            with broker.subscribe() as model:
                self.assertIs(browser, model)
                factory.assert_called_once()
                self.assertEqual(broker.clients, 2)
            broker._release_unused(capture)
            capture.release.assert_not_called()
        # Briefly retain it so an RGB/action switch does not race ESP32 teardown.
        with broker.subscribe() as switched:
            self.assertIs(switched, capture)
            factory.assert_called_once()
        broker._release_unused(capture)
        capture.release.assert_called_once()

    def test_existing_external_viewer_is_not_preempted(self):
        factory = Mock()
        broker = CameraBroker('http://192.0.2.1', capture_factory=factory)
        broker.request = Mock(return_value=(b'{"active":true}', 'application/json'))
        with self.assertRaisesRegex(RuntimeError, '其他网页'):
            with broker.subscribe():
                self.fail('must not open another camera stream')
        factory.assert_not_called()

    def test_browser_never_receives_stale_action_as_current(self):
        worker = ActionWorker('http://127.0.0.1/camera/stream')
        worker.row = {'scene_action': {'label': 'standing'}}
        worker.updated = 100
        with patch('action_web_server.time.monotonic', return_value=101):
            self.assertEqual(worker.snapshot()['prediction'], worker.row)
        with patch('action_web_server.time.monotonic', return_value=102):
            data = worker.snapshot()
        self.assertTrue(data['stale'])
        self.assertIsNone(data['prediction'])

    def test_stop_does_not_terminate_an_unrelated_process_and_clears_results(self):
        worker = ActionWorker('http://127.0.0.1/camera/stream')
        worker.row = {'scene_action': {'label': 'standing'}}
        worker.stop()
        self.assertEqual(worker.state, 'idle')
        self.assertIsNone(worker.row)


class ChatServiceTests(unittest.TestCase):
    def service(self, key='sk-test'):
        with patch('action_web_server.DEEPSEEK_API_KEY', key):
            return ChatService()

    def test_placeholder_key_is_reported_as_unconfigured(self):
        service = self.service('sk-在这里填入你的DeepSeekAPIKey')
        self.assertFalse(service.configured())
        with self.assertRaises(ChatError) as raised:
            service.complete({'messages': [{'role': 'user', 'content': '你好'}]})
        self.assertEqual(raised.exception.status, 503)

    def test_context_and_image_are_sent_to_deepseek(self):
        response = Mock()
        response.read.return_value = json.dumps(
            {'choices': [{'message': {'content': '现场需要注意。'}}]}).encode()
        response.__enter__ = Mock(return_value=response)
        response.__exit__ = Mock(return_value=False)
        service = self.service()
        with patch('action_web_server.urllib.request.urlopen', return_value=response) as opened:
            reply = service.complete({
                'messages': [{'role': 'user', 'content': '看截图'}],
                'context': '雷达：活动人员',
                'image': 'data:image/jpeg;base64,AAAA',
            })
        self.assertEqual(reply, '现场需要注意。')
        request = opened.call_args[0][0]
        self.assertEqual(request.full_url, 'https://api.deepseek.com/chat/completions')
        self.assertEqual(request.headers.get('Authorization'), 'Bearer sk-test')
        payload = json.loads(request.data)
        self.assertEqual(payload['model'], 'deepseek-flash')
        self.assertIn('雷达：活动人员', payload['messages'][0]['content'])
        self.assertEqual(payload['messages'][1]['content'][0]['text'], '看截图')
        self.assertEqual(payload['messages'][1]['content'][1]['image_url']['url'],
                         'data:image/jpeg;base64,AAAA')

    def test_last_message_must_be_from_user(self):
        service = self.service()
        with self.assertRaisesRegex(ChatError, '用户'):
            service.complete({'messages': [{'role': 'assistant', 'content': '在'}]})

    def test_invalid_image_is_rejected_before_network(self):
        service = self.service()
        with patch('action_web_server.urllib.request.urlopen') as opened:
            with self.assertRaisesRegex(ChatError, '图片'):
                service.complete({'messages': [{'role': 'user', 'content': '看'}],
                                  'image': 'http://example.com/a.jpg'})
        opened.assert_not_called()


if __name__ == '__main__':
    unittest.main()
