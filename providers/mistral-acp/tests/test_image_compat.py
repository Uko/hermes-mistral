import unittest
from vibe_bridge.context_handoff import prepare_context, ContextError, image_content_blocks
from vibe_bridge.completion_driver import CompletionDriver
from vibe_bridge.broker import Bridge
from vibe_bridge.vibe_import import to_vibe_history

IMAGE = {'type':'image_url','image_url':{'url':'data:image/png;base64,YWJj'}}

class ImageCompatibility(unittest.TestCase):
    def test_openai_image_maps_to_acp_image(self):
        self.assertEqual(image_content_blocks([{'type':'text','text':'look'},IMAGE]),
                         [{'type':'text','text':'look'},{'type':'image','mimeType':'image/png','data':'YWJj'}])

    def test_unsupported_image_forms_fail_closed_in_current_and_history(self):
        bad=[[], [{'type':'image_url','image_url':{'url':'https://example.invalid/a.png'}}],
             [{'type':'image_url','image_url':{'url':'data:image/png;base64,!!!'}}],
             [{'type':'image_url','image_url':{'url':'data:image/png;base64,YWJj','detail':'high'}}],
             [IMAGE,{'type':'text','text':'late'}],
             [{'type':'text','text':'a'},{'type':'text','text':'b'}],
             [{'type':'audio','data':'x'}]]
        for content in bad:
            with self.subTest(content=content,position='current'), self.assertRaises(ContextError):
                prepare_context([{'role':'system','content':'s'},{'role':'user','content':content}])
            with self.subTest(content=content,position='history'), self.assertRaises(ContextError):
                prepare_context([{'role':'system','content':'s'},{'role':'user','content':content},{'role':'user','content':'next'}])

    def test_tool_image_content_is_preserved(self):
        image={'type':'image_url','image_url':{'url':'data:image/png;base64,YWJj'}}
        rows=[
            {'role':'system','content':'identity'},
            {'role':'assistant','content':None,'tool_calls':[{'id':'call_A','type':'function','function':{'name':'browser_screenshot','arguments':'{}'}}]},
            {'role':'tool','tool_call_id':'call_A','content':[{'type':'text','text':'screenshot'},image]},
            {'role':'user','content':'next'},
        ]

        context=prepare_context(rows)
        converted=to_vibe_history(context.history)

        self.assertEqual(context.history[1]['content'],rows[2]['content'])
        self.assertEqual(converted[1].content,'screenshot')
        self.assertEqual(len(converted[1].images),1)
        self.assertEqual(converted[1].images[0].source.data,'YWJj')
        self.assertEqual(converted[1].images[0].mime_type,'image/png')

    def test_assistant_image_content_is_rejected(self):
        row={'role':'assistant','content':[IMAGE]}
        with self.assertRaises(ContextError):
            prepare_context([{'role':'system','content':'s'},row,{'role':'user','content':'next'}])

    def test_current_image_reaches_session_prompt(self):
        content=[{'type':'text','text':'look'}, IMAGE]
        rows=[{'role':'system','content':'identity'},{'role':'user','content':content}]
        context=prepare_context(rows)
        class Session:
            def prompt(self, sid, prompt, *, timeout):
                self.prompt_content=prompt
                return 'done','end_turn'
        session=Session(); broker=Bridge([])
        try:
            driver=CompletionDriver(broker,session,'sid',context_guard=lambda *args: True)
            self.assertEqual(driver.create(model='m',messages=rows).choices[0].message.content,'done')
            self.assertEqual(context.current_user,content)
            self.assertEqual(session.prompt_content,content)
        finally:
            broker.close()
