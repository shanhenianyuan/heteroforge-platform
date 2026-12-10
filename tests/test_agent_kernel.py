import json
import os
import unittest
from unittest.mock import patch
from urllib.request import Request

from backend.app.agent_kernel.runtime import _llm, validate_tool_arguments
from backend.app.agent_kernel.contracts import Tool
from backend.app.agent_kernel.policy import authorize, PolicyDenied

class FakeResponse:
    def __init__(self, body): self.body=body
    def __enter__(self): return self
    def __exit__(self,*args): return False
    def read(self): return json.dumps(self.body).encode()

class AgentKernelTests(unittest.TestCase):
    def test_anthropic_tool_call_normalized_to_kernel_contract(self):
        env={"HETEROFORGE_LLM_PROVIDER":"anthropic","HETEROFORGE_LLM_MODEL":"claude-test","HETEROFORGE_LLM_API_KEY":"secret","HETEROFORGE_LLM_BASE_URL":""}
        with patch.dict(os.environ,env,clear=False), patch("backend.app.agent_kernel.runtime.urllib.request.urlopen",return_value=FakeResponse({"content":[{"type":"text","text":"checking"},{"type":"tool_use","id":"toolu_1","name":"list_hardware","input":{}}]})) as call:
            msg,provider=_llm([{"role":"system","content":"system"},{"role":"user","content":"inspect"}], [{"type":"function","function":{"name":"list_hardware","description":"list","parameters":{"type":"object"}}}])
        self.assertEqual("list_hardware",msg["tool_calls"][0]["function"]["name"])
        self.assertIn("Anthropic",provider)
        request=call.call_args.args[0]
        self.assertIsInstance(request,Request)
        self.assertIn("input_schema",request.data.decode())

    def test_openai_api_key_uses_official_default_endpoint(self):
        body={"choices":[{"message":{"role":"assistant","content":"ok"}}]}
        env={"HETEROFORGE_LLM_PROVIDER":"openai_compatible","HETEROFORGE_LLM_MODEL":"gpt-test","HETEROFORGE_LLM_API_KEY":"test-key","HETEROFORGE_LLM_BASE_URL":""}
        with patch.dict(os.environ,env,clear=False), patch("backend.app.agent_kernel.runtime.urllib.request.urlopen",return_value=FakeResponse(body)) as call:
            msg,provider=_llm([{"role":"user","content":"hello"}],[])
        self.assertEqual("ok",msg["content"])
        self.assertIn("OpenAI-compatible",provider)
        self.assertEqual("https://api.openai.com/v1/chat/completions",call.call_args.args[0].full_url)

    def test_tool_arguments_enforce_required_types_and_allowlist(self):
        schema={"type":"object","additionalProperties":False,"properties":{"task_id":{"type":"integer"}},"required":["task_id"]}
        self.assertEqual({"task_id":1},validate_tool_arguments(schema,{"task_id":1}))
        for args in ({}, {"task_id":"1"}, {"task_id":1,"unsafe":True}, []):
            with self.assertRaises(ValueError): validate_tool_arguments(schema,args)

    def test_policy_allows_read_only_and_requires_approval_for_writes(self):
        read=Tool("get_project_context","read",{"type":"object"},lambda a,d:{})
        write=Tool("create_workflow","write",{"type":"object"},lambda a,d:{},side_effect=True,approval_required=True)
        self.assertEqual("allow",authorize(read,{}))
        self.assertEqual("allow",authorize(Tool("delegate_specialist","analysis",{"type":"object"},lambda a,d:{}),{}))
        self.assertEqual("allow",authorize(Tool("search_project_source","source search",{"type":"object"},lambda a,d:{}),{}))
        self.assertEqual("allow",authorize(Tool("read_project_source_file","source read",{"type":"object"},lambda a,d:{}),{}))
        self.assertEqual("allow",authorize(Tool("load_skill","read skill",{"type":"object"},lambda a,d:{}),{}))
        self.assertEqual("approval_required",authorize(write,{}))
        with self.assertRaises(PolicyDenied):
            authorize(Tool("shell_exec","shell",{"type":"object"},lambda a,d:{}),{})

if __name__ == "__main__": unittest.main()
