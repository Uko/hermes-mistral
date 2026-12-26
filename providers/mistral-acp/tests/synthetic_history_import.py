"""Synthetic-only setup helper for the isolated Docker ACP import probe."""
import asyncio
from vibe.core.config.models import SessionLoggingConfig
from vibe_bridge.vibe_import import import_history

async def run():
    messages=[
              {'role':'user','content':'SYNTHETIC_PREVIOUS_USER'},
              {'role':'assistant','content':None,'tool_calls':[{'id':'synthetic-call','type':'function','function':{'name':'clock','arguments':'{}'}}]},
              {'role':'tool','tool_call_id':'synthetic-call','content':'SYNTHETIC_TOOL_RESULT'},
              {'role':'assistant','content':'SYNTHETIC_PREVIOUS_ASSISTANT'}]
    sid=await import_history(messages,source_session_id='synthetic-acp-load',cwd='/tmp/work',save_dir=SessionLoggingConfig().save_dir)
    print(sid)

if __name__=='__main__': asyncio.run(run())
