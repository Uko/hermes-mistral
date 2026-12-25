import http.client
import json
import threading
import unittest

class ReadAliasTests(unittest.TestCase):
    def test_dynamic_collisions_are_aliased_without_renaming_other_tools(self):
        from vibe_bridge.provider_services import prepare_bridge_tools
        definitions=[{'name':'read_file','inputSchema':{'type':'object'}},
                     {'name':'terminal','inputSchema':{'type':'object'}},
                     {'name':'web_search','inputSchema':{'type':'object'}}]
        advertised,mapping=prepare_bridge_tools(definitions, native_names={'read_file','bash','web_search'})
        self.assertEqual([x['name'] for x in advertised],['hermes_read_file','terminal','hermes_web_search'])
        self.assertEqual(mapping,{'hermes_read_file':'read_file','terminal':'terminal','hermes_web_search':'web_search'})
        self.assertEqual(advertised[2]['inputSchema'],definitions[2]['inputSchema'])

    def test_generated_alias_cannot_collide_with_another_native_tool(self):
        from vibe_bridge.provider_services import prepare_bridge_tools
        with self.assertRaises(ValueError):
            prepare_bridge_tools([{'name':'read_file'}],native_names={'read_file','hermes_read_file'})

    def test_vibe_profile_prefers_the_alias_without_replacing_identity(self):
        import tempfile
        from pathlib import Path
        from vibe_bridge.container_runner import prepare_vibe_home
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); prompt=root/'identity';prompt.write_text('Unique Hermes identity.',encoding='utf-8')
            home=root/'vibe';home.mkdir()
            prepare_vibe_home(home,['hermes_read_file'],system_prompt_file=prompt)
            result=(home/'prompts/hermes.md').read_text(encoding='utf-8')
            self.assertTrue(result.startswith('Unique Hermes identity.'))
            self.assertIn('mcp_hermes.hermes_read_file',result)
            self.assertIn('read_file',result)
            self.assertIn('use the available hermes tools',result.lower())
    def test_read_file_advertised_with_distinct_preferred_name_and_schema(self):
        from vibe_bridge.provider_services import prepare_bridge_tools
        schema={'type':'object','properties':{'path':{'type':'string'}},'required':['path']}
        original=[{'name':'read_file','description':'Read a file','inputSchema':schema}, {'name':'terminal','description':'Run command','inputSchema':{'type':'object'}}]
        advertised,mapping=prepare_bridge_tools(original,native_names={'read_file','bash'})
        self.assertEqual([x['name'] for x in advertised],['hermes_read_file','terminal'])
        self.assertEqual(advertised[0]['inputSchema'],schema)
        self.assertIn('prefer',advertised[0]['description'].lower())
        self.assertEqual(mapping,{'hermes_read_file':'read_file','terminal':'terminal'})
        self.assertEqual(original[0]['name'],'read_file')

    def test_alias_collision_fails_closed(self):
        from vibe_bridge.provider_services import prepare_bridge_tools
        with self.assertRaises(ValueError):
            prepare_bridge_tools([{'name':'read_file'},{'name':'hermes_read_file'}],native_names={'read_file'})

    def test_mcp_alias_reaches_only_canonical_hermes_broker_name(self):
        from vibe_bridge.broker import Bridge
        from vibe_bridge.mcp_bridge import MCPBridge
        broker=Bridge(['read_file']); self.addCleanup(broker.close)
        server=MCPBridge(broker,[{'name':'hermes_read_file','inputSchema':{'type':'object'}}],token='test',timeout=2,tool_names={'hermes_read_file':'read_file'})
        server.start(); self.addCleanup(server.close)
        def request(body,session=None):
            c=http.client.HTTPConnection('127.0.0.1',server.port,timeout=4)
            h={'Content-Type':'application/json','Authorization':'Bearer test'}
            if session: h['Mcp-Session-Id']=session
            c.request('POST','/mcp',json.dumps(body),h); r=c.getresponse(); headers=dict(r.getheaders());data=json.loads(r.read());c.close();return headers,data
        headers,_=request({'jsonrpc':'2.0','id':1,'method':'initialize','params':{}})
        sid=headers['Mcp-Session-Id']; result=[]
        thread=threading.Thread(target=lambda:result.append(request({'jsonrpc':'2.0','id':2,'method':'tools/call','params':{'name':'hermes_read_file','arguments':{'path':'scratch'}}},sid)))
        thread.start(); call=broker.next_call(timeout=2)
        self.assertEqual((call.name,call.arguments),('read_file',{'path':'scratch'}))
        broker.resolve(call.id,{'text':'ok'});thread.join(3)
        self.assertFalse(thread.is_alive());self.assertEqual(result[0][1]['result']['structuredContent'],{'text':'ok'})
