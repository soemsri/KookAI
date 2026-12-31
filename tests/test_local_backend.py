import json
import os
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import patch

import local_backend as lb


class LocalBackendTests(unittest.TestCase):
    def setUp(self):
        lb._cache.clear()

    def test_exo_discovers_only_active_instances(self):
        inventory = {'data': [{'id': 'loaded', 'owned_by': 'exo'}, {'id': 'unloaded', 'owned_by': 'exo'}]}
        state = {'instances': {'one': {'MlxInstance': {'shardAssignments': {'modelId': 'loaded'}}}}}
        with patch.object(lb, '_request', side_effect=lambda path: iter([inventory if path == 'models' else state])):
            models = lb.discover_local_models(True)
        self.assertEqual([m['cli_model'] for m in models], ['local/loaded'])

    def test_ollama_discovers_thinking_capability_via_api_tags(self):
        models_payload = {
            'data': [
                {'id': 'inkling-2-mini:latest', 'owned_by': 'library'},
                {'id': 'plain-model:latest', 'owned_by': 'library'},
            ]
        }
        tags_payload = {
            'models': [
                {'name': 'inkling-2-mini:latest', 'model': 'inkling-2-mini:latest', 'capabilities': ['completion', 'tools', 'thinking']},
                {'name': 'plain-model:latest', 'model': 'plain-model:latest', 'capabilities': ['completion']},
            ]
        }

        def fake_request(path):
            if path == 'models':
                return iter([models_payload])
            if path == '/api/tags':
                return iter([tags_payload])
            raise AssertionError(f'Unexpected request path: {path}')

        with patch.object(lb, '_request', side_effect=fake_request) as req:
            models = lb.discover_local_models(True)
        self.assertEqual([c.args[0] for c in req.call_args_list], ['models', '/api/tags'])
        self.assertTrue(models[0]['capabilities']['thinking'])
        self.assertFalse(models[1]['capabilities']['thinking'])

    def test_generic_openai_server_does_not_probe_ollama_tags(self):
        with patch.object(lb, '_request', return_value=iter([{'data': [{'id': 'generic-model', 'owned_by': 'vllm'}]}])) as req:
            models = lb.discover_local_models(True)
        req.assert_called_once_with('models')
        self.assertFalse(models[0]['capabilities']['thinking'])
        self.assertFalse(models[0]['capabilities']['vision'])

    def test_llamacpp_discovers_vision_and_thinking_from_models_and_props(self):
        models_payload = {
            'data': [
                {
                    'id': 'Qwen4-35B-A3B',
                    'owned_by': 'llamacpp',
                    'architecture': {'input_modalities': ['text', 'image', 'video'], 'output_modalities': ['text']},
                }
            ]
        }
        props_payload = {
            'modalities': {'vision': True, 'video': True, 'audio': False},
            'chat_template_caps': {'supports_reasoning_effort': True},
        }

        def fake_request(path):
            if path == 'models':
                return iter([models_payload])
            if path == '/props':
                return iter([props_payload])
            raise AssertionError(f'Unexpected request path: {path}')

        with patch.object(lb, '_request', side_effect=fake_request) as req:
            models = lb.discover_local_models(True)
        self.assertEqual([c.args[0] for c in req.call_args_list], ['models', '/props'])
        self.assertEqual(models[0]['cli_model'], 'local/Qwen4-35B-A3B')
        self.assertTrue(models[0]['capabilities']['vision'])
        self.assertTrue(models[0]['capabilities']['thinking'])

        with patch.dict(os.environ, {'KOOKAI_LOCAL_VISION': '0', 'KOOKAI_LOCAL_THINKING': '0'}), \
             patch.object(lb, '_request', side_effect=fake_request):
            overridden = lb.discover_local_models(True)
        self.assertFalse(overridden[0]['capabilities']['vision'])
        self.assertFalse(overridden[0]['capabilities']['thinking'])

    def test_llamacpp_props_failure_falls_back_gracefully(self):
        models_payload = {
            'data': [
                {
                    'id': 'Qwen4-35B-A3B',
                    'owned_by': 'llamacpp',
                    'architecture': {'input_modalities': ['text', 'image']},
                }
            ]
        }

        def fake_request(path):
            if path == 'models':
                return iter([models_payload])
            if path == '/props':
                raise RuntimeError('HTTP 404')
            raise AssertionError(f'Unexpected request path: {path}')

        with patch.object(lb, '_request', side_effect=fake_request):
            models = lb.discover_local_models(True)
        self.assertEqual(len(models), 1)
        self.assertTrue(models[0]['capabilities']['vision'])
        self.assertTrue(models[0]['capabilities']['thinking'])

    def test_llamacpp_generic_model_discovers_capabilities_from_props(self):
        models_payload = {'data': [{'id': 'custom-model', 'owned_by': 'llamacpp'}]}
        props_payload = {
            'modalities': {'vision': True},
            'chat_template_caps': {'supports_reasoning_effort': True},
        }

        def fake_request(path):
            if path == 'models':
                return iter([models_payload])
            if path == '/props':
                return iter([props_payload])
            raise AssertionError(f'Unexpected request path: {path}')

        with patch.object(lb, '_request', side_effect=fake_request):
            models = lb.discover_local_models(True)
        self.assertTrue(models[0]['capabilities']['vision'])
        self.assertTrue(models[0]['capabilities']['thinking'])

    def test_discovers_vision_capability_from_name_ollama_and_env(self):
        with patch.object(lb, '_request', return_value=iter([{'data': [{'id': 'deepseek-ai/DeepSeek-V4-Flash-Vision-Exp', 'owned_by': 'vllm'}]}])):
            vllm_vision = lb.discover_local_models(True)
        self.assertTrue(vllm_vision[0]['capabilities']['vision'])

        ollama_models = {'data': [{'id': 'llava-phi:latest', 'owned_by': 'library'}]}
        ollama_tags = {'models': [{'name': 'llava-phi:latest', 'capabilities': ['completion', 'vision']}]}
        with patch.object(lb, '_request', side_effect=lambda p: iter([ollama_models if p == 'models' else ollama_tags])):
            ollama_res = lb.discover_local_models(True)
        self.assertTrue(ollama_res[0]['capabilities']['vision'])

        with patch.dict(os.environ, {'KOOKAI_LOCAL_VISION': '1'}), \
             patch.object(lb, '_request', return_value=iter([{'data': [{'id': 'plain-model', 'owned_by': 'vllm'}]}])):
            forced_on = lb.discover_local_models(True)
        self.assertTrue(forced_on[0]['capabilities']['vision'])

        with patch.dict(os.environ, {'KOOKAI_LOCAL_VISION': '0'}), \
             patch.object(lb, '_request', return_value=iter([{'data': [{'id': 'deepseek-ai/DeepSeek-V4-Flash-Vision-Exp', 'owned_by': 'vllm'}]}])):
            forced_off = lb.discover_local_models(True)
        self.assertFalse(forced_off[0]['capabilities']['vision'])
        self.assertTrue(forced_off[0]['capabilities']['thinking'])

        with patch.dict(os.environ, {'KOOKAI_LOCAL_THINKING': '0'}), \
             patch.object(lb, '_request', return_value=iter([{'data': [{'id': 'deepseek-ai/DeepSeek-V4-Flash-Vision-Exp', 'owned_by': 'vllm'}]}])):
            thinking_off = lb.discover_local_models(True)
        self.assertFalse(thinking_off[0]['capabilities']['thinking'])

    def test_magnitude_model_uses_display_name_and_reasoning_efforts(self):
        payload = {
            'data': [
                {
                    'id': 'local:qwen4-35b-a3b-uncensored-q4_k_m:08246ba38eb5',
                    'owned_by': 'folder',
                    'name': 'Qwen4 35B A3B Uncensored',
                    'reasoning': {
                        'supported_efforts': ['none', 'low', 'high', 'xhigh'],
                        'default_effort': 'high',
                    },
                }
            ]
        }
        with patch.object(lb, '_request', return_value=iter([payload])):
            models = lb.discover_local_models(True)
        self.assertEqual(len(models), 1)
        self.assertEqual(models[0]['label'], 'Qwen4 35B A3B Uncensored (Local)')
        self.assertEqual(models[0]['cli_model'], 'local/local:qwen4-35b-a3b-uncensored-q4_k_m:08246ba38eb5')
        self.assertTrue(models[0]['capabilities']['thinking'])

        with patch.dict(os.environ, {'KOOKAI_LOCAL_THINKING': '1'}), \
             patch.object(lb, '_request', return_value=iter([{'data': [{'id': 'generic-model', 'owned_by': 'vllm'}]}])):
            thinking_on = lb.discover_local_models(True)
        self.assertTrue(thinking_on[0]['capabilities']['thinking'])

    def test_unreachable_server_has_no_models(self):
        with patch.object(lb, '_request', side_effect=OSError('offline')):
            self.assertEqual(lb.discover_local_models(True), [])

    def test_aliases_do_not_collide_with_cloud(self):
        with patch.object(lb, '_request', return_value=iter([{'data': [{'id': 'gpt-4'}, {'id': 'gpt-4'}]}])):
            models = lb.discover_local_models(True)
        self.assertEqual(len(models), 1)
        self.assertNotEqual(models[0]['cli_model'], 'gpt-4')

    def test_stream_over_real_http_and_conversation_payload(self):
        captured = []
        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args): pass
            def do_POST(self):
                captured.append((self.path, json.loads(self.rfile.read(int(self.headers['Content-Length'])))))
                self.send_response(200)
                self.send_header('Content-Type', 'text/event-stream')
                self.end_headers()
                self.wfile.write(b'data: {"choices":[{"delta":{"content":"hello"},"finish_reason":null}]}\n\n')
                self.wfile.write(b'data: {"choices":[{"delta":{"content":" world"},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n')
        server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with patch.dict(os.environ, {'KOOKAI_LOCAL_LLM_URL': f'http://127.0.0.1:{server.server_port}/v1'}):
                messages = [{'role': 'user', 'content': 'prior'}, {'role': 'assistant', 'content': 'reply'}, {'role': 'user', 'content': 'next'}]
                result = lb.complete_local({'cli_model': 'local/test', 'capabilities': {'thinking': False}}, messages)
            self.assertEqual(result, 'hello world')
            self.assertEqual(captured[0][0], '/v1/chat/completions')
            self.assertEqual(captured[0][1]['messages'], messages)
            self.assertEqual(captured[0][1]['model'], 'test')
        finally:
            server.shutdown(); server.server_close(); thread.join()

    def test_cancelled_request_never_connects(self):
        cancel = threading.Event(); cancel.set()
        with self.assertRaises(lb.LocalRequestCancelled):
            list(lb._request('chat/completions', {}, cancel))

    def test_stream_error_and_truncation_are_not_success(self):
        model = {'cli_model': 'local/test', 'capabilities': {'thinking': False}}
        for events in ([{'error': {'message': 'bad'}}], [{'choices': [{'delta': {'content': 'partial'}}]}], []):
            with self.subTest(events=events), patch.object(lb, '_request', return_value=iter(events)):
                with self.assertRaises(RuntimeError):
                    lb.complete_local(model, [])

class LocalChatIntegrationTests(unittest.TestCase):
    def test_chat_roundtrip_persists_and_restores_history(self):
        import tempfile
        import main
        with tempfile.TemporaryDirectory() as tmp, \
             patch.object(main, 'CANONICAL_CONVERSATIONS_FILE', tmp + '/conversations.json'), \
             patch.object(main, 'CONVERSATION_METADATA_FILE', tmp + '/metadata.json'), \
             patch.object(main, 'get_workspace_alignment_context', return_value=''), \
             patch.object(main, 'in_memory_chats', {}), \
             patch.object(main, 'should_use_claude_local_harness', return_value=False), \
             patch.object(main, 'should_use_dsh_harness', return_value=False), \
             patch.object(main, 'should_use_qwen_harness', return_value=False), \
             patch.object(main, 'complete_local', return_value='local reply') as complete, \
             patch.object(main, 'discover_local_models') as discover:
            discover.return_value = [{'id': 'local-test', 'label': 'Test (Local)', 'provider': 'local',
                'cli_model': 'local/test', 'enabled': True, 'capabilities': {
                    'thinking': False, 'thinking_required': False, 'effort': [], 'speed': []}}]
            req = main.ChatRequest(message='first', model='local-test', provider='local',
                                   workspace='KookAI', target='Sandbox', conversation_id='local-test-chat')
            result = main.build_chat_response(req)
            self.assertEqual(result['reply'], 'local reply')
            self.assertEqual(result['provider'], 'local')
            main.in_memory_chats.clear()
            req.message = 'second'
            main.build_chat_response(req)
            sent = complete.call_args.args[1]
            self.assertEqual([m['content'] for m in sent[1:]], ['first', 'local reply', 'second'])
            record = main.get_canonical_conversation('local-test-chat')
            self.assertEqual(len(record['messages']), 4)

    def test_local_harness_roundtrip_persists_and_resumes_qwen_session(self):
        import subprocess
        import tempfile
        import main

        calls = []

        def fake_run_agent(cmd, cwd_path, **kwargs):
            calls.append((list(cmd), cwd_path, kwargs.get('stdin_text', '')))
            out = "\n".join([
                json.dumps({"type": "system", "subtype": "init", "session_id": "qwen-ses-1"}),
                json.dumps({"type": "result", "subtype": "success", "session_id": "qwen-ses-1", "is_error": False, "result": "harness reply"}),
            ])
            return subprocess.CompletedProcess(cmd, 0, stdout=out, stderr="")

        with tempfile.TemporaryDirectory() as tmp, \
             patch.object(main, 'CANONICAL_CONVERSATIONS_FILE', tmp + '/conversations.json'), \
             patch.object(main, 'CONVERSATION_METADATA_FILE', tmp + '/metadata.json'), \
             patch.object(main, 'get_workspace_alignment_context', return_value=''), \
             patch.object(main, 'in_memory_chats', {}), \
             patch.object(main, 'convo_id_mapping', {}), \
             patch.object(main, 'should_use_claude_local_harness', return_value=False), \
             patch.object(main, 'should_use_dsh_harness', return_value=False), \
             patch.object(main, 'should_use_qwen_harness', return_value=True), \
             patch.object(main, 'resolve_qwen_executable', return_value='/usr/local/bin/qwen'), \
             patch.object(main, 'run_agent_command', side_effect=fake_run_agent), \
             patch.object(main, 'discover_local_models') as discover:
            discover.return_value = [{'id': 'local-test', 'label': 'Test (Local)', 'provider': 'local',
                'cli_model': 'local/qwen-local', 'enabled': True, 'capabilities': {
                    'thinking': False, 'thinking_required': False, 'effort': [], 'speed': []}}]
            req1 = main.ChatRequest(message='edit file', model='local-test', provider='local',
                                    workspace='KookAI', target='Sandbox', conversation_id='temp-local-1')
            res1 = main.build_chat_response(req1)
            self.assertEqual(res1['reply'], 'harness reply')
            self.assertEqual(res1['provider'], 'local')
            self.assertEqual(res1['conversation_id'], 'local_qwen_qwen-ses-1')
            self.assertIn('auto-edit', calls[0][0])
            self.assertNotIn('--resume', calls[0][0])
            record = main.get_canonical_conversation('local_qwen_qwen-ses-1')
            self.assertEqual(len(record['messages']), 2)

            req2 = main.ChatRequest(message='run tests', model='local-test', provider='local',
                                    workspace='KookAI', target='Real', conversation_id='local_qwen_qwen-ses-1')
            res2 = main.build_chat_response(req2)
            self.assertEqual(res2['conversation_id'], 'local_qwen_qwen-ses-1')
            self.assertIn('yolo', calls[1][0])
            resume_idx = calls[1][0].index('--resume')
            self.assertEqual(calls[1][0][resume_idx + 1], 'qwen-ses-1')

    def test_local_failure_never_falls_back_to_cloud(self):
        import main
        with patch.object(main, 'run_local_llm', side_effect=RuntimeError('offline')), \
             patch.object(main, 'is_provider_available') as available:
            result, _ = main.run_selected_cli('private prompt', 'local-test', 'test', 'Sandbox', 'KookAI', 'local')
            self.assertIn('offline', result)
            available.assert_not_called()

    def test_cancel_propagates_without_fallback(self):
        import main
        event = threading.Event(); event.set()
        with self.assertRaises(main.AgentCommandCancelled):
            main.run_selected_cli('hello', 'local-test', 'test', 'Sandbox', 'KookAI', 'local', cancel_event=event)

    def test_legacy_catalog_excludes_local_unless_requested(self):
        import asyncio
        import main
        from types import SimpleNamespace
        catalog = {'schema_version': 1, 'catalog_version': 'test', 'default_model': 'cloud', 'models': [
            {'id': 'cloud', 'provider': 'agy', 'enabled': True},
            {'id': 'local-test', 'provider': 'local', 'enabled': True}]}
        # The cooldown only applies to a previously synced path. Stub the
        # worker itself so a cold test cannot write the host's real catalog.
        with patch.object(main, 'load_runtime_model_catalog', side_effect=lambda: json.loads(json.dumps(catalog))), \
             patch.object(main, 'model_catalog_sync_task', return_value=None):
            req = SimpleNamespace(headers={}, query_params={}, client=SimpleNamespace(host='127.0.0.1'))
            legacy = json.loads(asyncio.run(main.get_models(req)).body)
            current = json.loads(asyncio.run(main.get_models(req, include_local=True)).body)
        self.assertEqual(len(legacy['models']), 1)
        self.assertEqual(len(current['models']), 2)

    def test_cancellation_interrupts_a_waiting_http_response(self):
        import time
        started = threading.Event()
        release = threading.Event()
        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args): pass
            def do_POST(self):
                self.rfile.read(int(self.headers['Content-Length']))
                started.set()
                release.wait(5)
        server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        cancel = threading.Event()
        errors = []
        def request():
            try:
                list(lb._request('chat/completions', {}, cancel))
            except Exception as exc:
                errors.append(exc)
        try:
            with patch.dict(os.environ, {'KOOKAI_LOCAL_LLM_URL': f'http://127.0.0.1:{server.server_port}/v1'}):
                client = threading.Thread(target=request)
                client.start()
                self.assertTrue(started.wait(2))
                cancel.set()
                client.join(2)
                self.assertFalse(client.is_alive())
                self.assertIsInstance(errors[0], lb.LocalRequestCancelled)
        finally:
            release.set()
            server.shutdown(); server.server_close(); worker.join()


class LocalEndpointRoutingTests(unittest.TestCase):
    """Explicit non-default endpoint discovery/routing (the DGX 1214 tunnel)."""

    def setUp(self):
        lb._cache.clear()

    def test_explicit_endpoint_discovery_tags_models_and_routes_auth(self):
        captured = []

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                captured.append((self.path, self.headers.get("Authorization")))
                payload = {
                    "data": [
                        {
                            "id": "DeepSeek-V4.1-Flash-1214",
                            "owned_by": "tensorfold",
                            "reasoning": {"supported_efforts": ["low", "high"]},
                            "capabilities": {"vision": True},
                        }
                    ]
                }
                body = json.dumps(payload).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        base = f"http://127.0.0.1:{server.server_port}/v1"
        try:
            models = lb.discover_local_models(
                True, base_url=base, api_key="sk-tf-explicit", endpoint="dgx1214"
            )
            self.assertEqual(captured[-1], ("/v1/models", "Bearer sk-tf-explicit"))
            self.assertEqual(len(models), 1)
            model = models[0]
            self.assertEqual(model["local_endpoint"], "dgx1214")
            self.assertEqual(model["label"], "DeepSeek-V4.1-Flash-1214 (Local)")
            self.assertEqual(model["id"], "local-5f3b9dd69de0")
            self.assertEqual(model["cli_model"], "local/DeepSeek-V4.1-Flash-1214")
            self.assertEqual(model["provider"], "local")
            self.assertEqual(model["usage_bucket"], "local")
            self.assertTrue(model["capabilities"]["thinking"])
            self.assertTrue(model["capabilities"]["vision"])

            # Explicit empty key means no Authorization header; force bypasses cache.
            lb.discover_local_models(
                True, base_url=base, api_key="", endpoint="dgx1214"
            )
            self.assertEqual(captured[-1], ("/v1/models", None))

            # Primary endpoint keeps the env-driven URL/key and is cached separately.
            with patch.dict(
                os.environ,
                {
                    "KOOKAI_LOCAL_LLM_URL": base,
                    "KOOKAI_LOCAL_LLM_API_KEY": "primary-key",
                },
            ):
                primary = lb.discover_local_models(True)
            self.assertEqual(captured[-1], ("/v1/models", "Bearer primary-key"))
            self.assertEqual(primary[0]["local_endpoint"], "primary")
            self.assertEqual(primary[0]["id"], model["id"])
            self.assertIn(("dgx1214", base), lb._cache)
            self.assertIn(("primary", base), lb._cache)

            # A cached non-default endpoint call must not re-contact the server.
            before = len(captured)
            cached = lb.discover_local_models(
                False, base_url=base, api_key="sk-tf-explicit", endpoint="dgx1214"
            )
            self.assertEqual(len(captured), before)
            self.assertEqual(cached[0]["id"], model["id"])
        finally:
            server.shutdown()
            server.server_close()
            worker.join()

    def test_complete_local_uses_explicit_endpoint_and_bearer(self):
        captured = []

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length))
                captured.append((self.path, self.headers.get("Authorization"), body))
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                self.wfile.write(b'data: {"choices":[{"delta":{"content":"hi"},"finish_reason":null}]}\n\n')
                self.wfile.write(b'data: {"choices":[{"delta":{"content":"!"},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n')

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        base = f"http://127.0.0.1:{server.server_port}/v1"
        try:
            model = {
                "cli_model": "local/DeepSeek-V4.1-Flash-1214",
                "capabilities": {"thinking": True},
            }
            # The primary env URL is deliberately unreachable: explicit endpoint must win.
            with patch.dict(
                os.environ,
                {"KOOKAI_LOCAL_LLM_URL": "http://127.0.0.1:1/v1", "KOOKAI_LOCAL_LLM_API_KEY": "primary-key"},
            ):
                reply = lb.complete_local(
                    model,
                    [{"role": "user", "content": "x"}],
                    thinking=True,
                    base_url=base,
                    api_key="sk-tf-explicit",
                )
            self.assertEqual(reply, "hi!")
            self.assertEqual(len(captured), 1)
            path, auth, body = captured[0]
            self.assertEqual(path, "/v1/chat/completions")
            self.assertEqual(auth, "Bearer sk-tf-explicit")
            self.assertEqual(body["model"], "DeepSeek-V4.1-Flash-1214")
            self.assertTrue(body["enable_thinking"])
        finally:
            server.shutdown()
            server.server_close()
            worker.join()

    def test_complete_local_sheds_oldest_history_and_retries_on_context_overflow(self):
        captured_messages = []

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length))
                msgs = body.get("messages") or []
                captured_messages.append(msgs)
                total_chars = sum(len(m.get("content", "")) for m in msgs)
                if total_chars > 120:
                    err = json.dumps(
                        {
                            "error": {
                                "message": (
                                    f"the prompt is {total_chars} tokens, which leaves no room "
                                    "in the 120-token context window (secret=sk-do-not-leak)"
                                ),
                                "type": "invalid_request_error",
                                "param": None,
                                "code": "context_length_exceeded",
                            }
                        }
                    ).encode("utf-8")
                    self.send_response(400)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(err)))
                    self.end_headers()
                    self.wfile.write(err)
                    return
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                self.wfile.write(
                    b'data: {"choices":[{"delta":{"content":"recovered"},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n'
                )

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        base = f"http://127.0.0.1:{server.server_port}/v1"
        try:
            model = {
                "cli_model": "local/Qwen/Qwen4-35B-A3B",
                "capabilities": {"thinking": False},
            }
            messages = [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "u1 " + ("x" * 70)},
                {"role": "assistant", "content": "a1 " + ("y" * 70)},
                {"role": "user", "content": "u2"},
                {"role": "assistant", "content": "a2"},
                {"role": "user", "content": "Hi"},
            ]
            reply = lb.complete_local(model, messages, base_url=base, api_key="")
            self.assertEqual(reply, "recovered")
            self.assertGreaterEqual(len(captured_messages), 2)
            final_attempt = captured_messages[-1]
            self.assertEqual(final_attempt[0], {"role": "system", "content": "sys"})
            self.assertEqual(final_attempt[1]["role"], "user")
            self.assertEqual(final_attempt[-1], {"role": "user", "content": "Hi"})
        finally:
            server.shutdown()
            server.server_close()
            worker.join()

    def test_single_oversized_prompt_raises_context_error_without_leaking_body(self):
        calls = []

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                calls.append(1)
                self.rfile.read(int(self.headers.get("Content-Length", "0")))
                err = json.dumps(
                    {
                        "error": {
                            "message": (
                                "the prompt is 65031 tokens, which leaves no room "
                                "in the 16384-token context window sk-secret-token"
                            ),
                            "type": "invalid_request_error",
                            "code": "context_length_exceeded",
                        }
                    }
                ).encode("utf-8")
                self.send_response(400)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(err)))
                self.end_headers()
                self.wfile.write(err)

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        base = f"http://127.0.0.1:{server.server_port}/v1"
        try:
            model = {
                "cli_model": "local/Qwen/Qwen4-35B-A3B",
                "capabilities": {"thinking": False},
            }
            with self.assertRaises(lb.LocalContextLengthExceeded) as ctx:
                lb.complete_local(
                    model,
                    [
                        {"role": "system", "content": "sys"},
                        {"role": "user", "content": "huge"},
                    ],
                    base_url=base,
                    api_key="",
                )
            self.assertEqual(len(calls), 1)
            msg = str(ctx.exception)
            self.assertIn("65031", msg)
            self.assertIn("16384", msg)
            self.assertIn("context window", msg)
            self.assertNotIn("sk-secret-token", msg)
            self.assertNotIn("check the model is running", msg)
        finally:
            server.shutdown()
            server.server_close()
            worker.join()

    def test_splash_discovers_top_level_vision_thinking_and_dedupes_local_root_alias(self):
        import local_backend as lb

        splash_payload = {
            "object": "list",
            "data": [
                {
                    "id": "local/Qwen4-35B-A3B",
                    "owned_by": "splash",
                    "vision": True,
                    "input_modalities": ["text", "image", "pdf"],
                    "reasoning": {"thinks": True, "efforts": ["low", "high", "xhigh"]},
                },
                {
                    "id": "Qwen4-35B-A3B",
                    "owned_by": "splash",
                    "root": "local/Qwen4-35B-A3B",
                    "vision": True,
                    "input_modalities": ["text", "image", "pdf"],
                    "reasoning": {"thinks": True, "efforts": ["low", "high", "xhigh"]},
                },
            ],
        }
        lb.clear_discovery_cache()
        with patch.object(lb, "_request", return_value=iter([splash_payload])):
            models = lb.discover_local_models(force=True)
        self.assertEqual(len(models), 1)
        self.assertEqual(models[0]["label"], "Qwen4-35B-A3B (Local)")
        self.assertEqual(models[0]["cli_model"], "local/Qwen4-35B-A3B")
        self.assertTrue(models[0]["capabilities"]["vision"])
        self.assertTrue(models[0]["capabilities"]["thinking"])

    def test_complete_local_forwards_session_affinity_header(self):
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        import json as _json
        import threading
        import local_backend as lb

        seen_headers = []

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                seen_headers.append(dict(self.headers))
                _ = self.rfile.read(int(self.headers.get("Content-Length", "0")))
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                chunk = _json.dumps(
                    {"choices": [{"delta": {"content": "ok"}, "finish_reason": "stop"}]}
                )
                self.wfile.write(f"data: {chunk}\n\ndata: [DONE]\n\n".encode("utf-8"))

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        base = f"http://127.0.0.1:{server.server_port}/v1"
        try:
            model = {"cli_model": "local/Qwen4-35B-A3B", "capabilities": {"thinking": False}}
            reply = lb.complete_local(
                model,
                [{"role": "user", "content": "hi"}],
                base_url=base,
                api_key="",
                session_id="local_conv_affinity_42",
            )
            self.assertEqual(reply, "ok")
            self.assertEqual(len(seen_headers), 1)
            lowered = {k.lower(): v for k, v in seen_headers[0].items()}
            self.assertEqual(lowered.get("x-session-id"), "local_conv_affinity_42")
        finally:
            server.shutdown()
            server.server_close()
            worker.join()
