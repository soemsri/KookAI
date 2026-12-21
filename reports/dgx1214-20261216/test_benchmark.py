"""Offline checks for the measurement client; never written to hardware results."""
import io
import json
import unittest
from unittest.mock import patch
import urllib.error
import benchmark as b


class Measurements(unittest.TestCase):
    def stream(self, chunks, finish=True):
        return io.BytesIO(b"".join(b"data: "+json.dumps(c).encode()+b"\n" for c in chunks)
                          +(b"data: [DONE]\n" if finish else b""))

    def test_does_not_count_role_metadata_as_first_token(self):
        chunks=[{"choices":[{"delta":{"role":"assistant"}}]},
                {"choices":[{"delta":{"content":"a"}}]},
                {"choices":[{"delta":{"content":"b"},"finish_reason":"stop"}]},
                {"usage":{"prompt_tokens":10,"completion_tokens":3,"prompt_tokens_details":{"cached_tokens":2}}}]
        with patch.object(b,"request",return_value=self.stream(chunks)), patch.object(b.time,"monotonic",side_effect=[1,3,4,5]):
            r=b.completion("test")
        self.assertEqual((r["_text"],r["ttft_s"],r["prefill"],r["decode"]),("ab",2,4,2))

    def test_interrupted_stream_has_no_result(self):
        with patch.object(b,"request",return_value=self.stream([{"choices":[{"delta":{"content":"partial"}}]}],False)):
            with self.assertRaisesRegex(ValueError,"incomplete stream"):
                b.completion("test")

    def test_unrelated_http_error_is_not_a_successful_limit_test(self):
        e=urllib.error.HTTPError(b.URL,401,"unauthorized",{},io.BytesIO(b"bad API key"))
        with patch.object(b,"completion",side_effect=e):
            self.assertFalse(b.too_large("test",32,r"context")["pass"])

    def test_context_limit_rejection(self):
        e=urllib.error.HTTPError(b.URL,400,"bad request",{},io.BytesIO(b"exceeds context length"))
        with patch.object(b,"completion",side_effect=e):
            self.assertTrue(b.too_large("test",32,r"context")["pass"])

    def test_context_limit_sse_rejection(self):
        err={"code":"context_length_exceeded","type":"invalid_request_error","message":"exceeds the context window"}
        with patch.object(b,"request",return_value=self.stream([{"error":err}])):
            self.assertTrue(b.too_large("test",32,r"context")["pass"])

    def test_unrelated_sse_error_is_not_context_rejection(self):
        err={"code":"engine_error","type":"server_error","message":"context was requested when engine failed"}
        with patch.object(b,"request",return_value=self.stream([{"error":err}])):
            self.assertFalse(b.too_large("test",32,r"context")["pass"])

    def test_wrong_model_in_stream_is_not_the_target(self):
        with patch.object(b,"request",return_value=self.stream([{"model":"another"}])):
            with self.assertRaisesRegex(RuntimeError,"unexpected model"):
                b.completion("test")


if __name__=="__main__":
    unittest.main()
